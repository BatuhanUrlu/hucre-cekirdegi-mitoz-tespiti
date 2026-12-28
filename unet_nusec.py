"""NuSeC cekirdek segmentasyonu: ResNet34 kodlayicili U-Net.

Model 3 sinif tahmin eder: arka plan, cekirdek ici, cekirdek siniri.
Sinir sinifi, bitisik cekirdeklerin watershed ile ayrilmasini saglar.

    python unet_nusec.py egit
    python unet_nusec.py test
"""
import argparse
import csv
import os
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from skimage.measure import label
from skimage.morphology import remove_small_objects
from skimage.segmentation import find_boundaries, watershed
from torchvision.models import ResNet34_Weights, resnet34

import ortak as o

CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"
AGIRLIK = o.MODEL / "unet_nusec.pt"
ORT = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
MIN_ALAN = 30


# ------------------------------------------------------------------ model
def cift_konv(g, c):
    return nn.Sequential(
        nn.Conv2d(g, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(True),
        nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(True))


class UNet(nn.Module):
    def __init__(self, sinif=3, onegitimli=True):
        super().__init__()
        r = resnet34(weights=ResNet34_Weights.DEFAULT if onegitimli else None)
        self.k0 = nn.Sequential(r.conv1, r.bn1, r.relu)      # 1/2,  64
        self.k1 = nn.Sequential(r.maxpool, r.layer1)         # 1/4,  64
        self.k2, self.k3, self.k4 = r.layer2, r.layer3, r.layer4  # 128, 256, 512
        self.c4 = cift_konv(512 + 256, 256)
        self.c3 = cift_konv(256 + 128, 128)
        self.c2 = cift_konv(128 + 64, 64)
        self.c1 = cift_konv(64 + 64, 64)
        self.c0 = cift_konv(64, 32)
        self.cikis = nn.Conv2d(32, sinif, 1)

    @staticmethod
    def buyut(x):
        return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)

    def forward(self, x):
        e0 = self.k0(x)
        e1 = self.k1(e0)
        e2 = self.k2(e1)
        e3 = self.k3(e2)
        e4 = self.k4(e3)
        d = self.c4(torch.cat([self.buyut(e4), e3], 1))
        d = self.c3(torch.cat([self.buyut(d), e2], 1))
        d = self.c2(torch.cat([self.buyut(d), e1], 1))
        d = self.c1(torch.cat([self.buyut(d), e0], 1))
        return self.cikis(self.c0(self.buyut(d)))


# ------------------------------------------------------------------- veri
def hedef_uret(maske):
    """0: arka plan, 1: cekirdek ici, 2: cekirdek siniri (cekirdegin icinde kalan)."""
    h = (maske > 0).astype(np.uint8)
    h[find_boundaries(maske, connectivity=2, mode="inner") & (maske > 0)] = 2
    return h


def yukle(liste):
    return [(o.oku(g), hedef_uret(o.nusec_maske(m))) for g, m in liste]


class Parcalar(torch.utils.data.Dataset):
    """Goruntulerden rastgele, artirilmis parcalar."""

    def __init__(self, veri, boyut=384, tekrar=8):
        self.v, self.b, self.t = veri, boyut, tekrar

    def __len__(self):
        return len(self.v) * self.t

    def __getitem__(self, i):
        im, h = self.v[i % len(self.v)]
        r = np.random.default_rng(int(torch.randint(0, 2**31, (1,))))
        kes = int(self.b * r.uniform(0.75, 1.3))
        y, x = r.integers(0, im.shape[0] - kes), r.integers(0, im.shape[1] - kes)
        im = cv2.resize(im[y:y + kes, x:x + kes], (self.b, self.b), interpolation=cv2.INTER_LINEAR)
        h = cv2.resize(h[y:y + kes, x:x + kes], (self.b, self.b), interpolation=cv2.INTER_NEAREST)
        k = int(r.integers(4))
        im, h = np.rot90(im, k), np.rot90(h, k)
        if r.random() < 0.5:
            im, h = im[:, ::-1], h[:, ::-1]
        im = im.astype(np.float32) / 255
        # Boya farkliliklarina dayaniklilik: kanal basina kazanc + parlaklik/kontrast
        im = im * r.uniform(0.88, 1.12, 3).astype(np.float32)
        im = (im - im.mean()) * r.uniform(0.8, 1.2) + im.mean() + r.uniform(-0.08, 0.08)
        if r.random() < 0.2:
            im = cv2.GaussianBlur(im, (3, 3), 0)
        im = (np.clip(im, 0, 1).astype(np.float32) - ORT) / STD
        return (torch.from_numpy(im.transpose(2, 0, 1).copy()),
                torch.from_numpy(h.astype(np.int64).copy()))


def kayip(cikti, hedef):
    ce = F.cross_entropy(cikti, hedef, weight=torch.tensor([1.0, 1.0, 2.0], device=cikti.device))
    p = cikti.float().softmax(1)
    t = F.one_hot(hedef, 3).permute(0, 3, 1, 2).float()
    kes = (p * t).sum((0, 2, 3))
    dice = 1 - (2 * kes + 1) / (p.sum((0, 2, 3)) + t.sum((0, 2, 3)) + 1)
    return ce + dice.mean()


# ----------------------------------------------------------------- tahmin
@torch.no_grad()
def olasilik(model, im, tta=True):
    """Tam goruntu icin 3 x H x W olasilik. tta: 4 yansitmanin ortalamasi."""
    H, W = im.shape[:2]
    ph, pw = -H % 32, -W % 32
    x = cv2.copyMakeBorder(im, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
    x = ((x.astype(np.float32) / 255 - ORT) / STD).transpose(2, 0, 1)
    x = torch.from_numpy(x)[None].to(CIHAZ)
    top = 0
    eksenler = [(), (2,), (3,), (2, 3)] if tta else [()]
    for e in eksenler:
        with torch.autocast(CIHAZ, enabled=CIHAZ == "cuda"):
            y = model(torch.flip(x, e) if e else x)
        y = y.float().softmax(1)
        top = top + (torch.flip(y, e) if e else y)
    return (top / len(eksenler))[0, :, :H, :W].cpu().numpy()


def nesnelere_ayir(p):
    """Olasilik haritasindan numarali cekirdek maskesi."""
    on = ndi.binary_fill_holes(p[1] + p[2] > 0.5)
    on = remove_small_objects(on, MIN_ALAN)
    ic = remove_small_objects((p[1] > 0.5) & on, 15)
    if not ic.any():
        return label(on).astype(np.int32)
    uzaklik = ndi.distance_transform_edt(on)
    et = watershed(-uzaklik, label(ic), mask=on)
    kalan = label(on & (et == 0))      # isaretcisi olmayan kucuk cekirdekler
    et[kalan > 0] = kalan[kalan > 0] + et.max()
    return et.astype(np.int32)


def model_yukle(yol=AGIRLIK):
    if not yol.exists():
        raise FileNotFoundError(f"Model yok: {yol}. Once 'python main.py egit' calistirin.")
    m = UNet(onegitimli=False).to(CIHAZ)
    m.load_state_dict(torch.load(yol, map_location=CIHAZ, weights_only=True))
    return m.eval()


# ---------------------------------------------------------------- olcutler
def piksel_say(t, g):
    return np.array([(t & g).sum(), (t & ~g).sum(), (~t & g).sum(), (~t & ~g).sum()], np.int64)


def piksel_olcut(s):
    tp, fp, fn, tn = (float(v) for v in s)
    return {"dice": 2 * tp / max(2 * tp + fp + fn, 1), "iou": tp / max(tp + fp + fn, 1),
            "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
            "accuracy": (tp + tn) / (tp + fp + fn + tn)}


def nesne_say(t, g, esik=0.5):
    """IoU > esik ile bire bir eslesen cekirdekler: TP, FP, FN, eslesen IoU toplami."""
    _, t = np.unique(t, return_inverse=True)
    _, g = np.unique(g, return_inverse=True)
    t, g = t.reshape(-1), g.reshape(-1)
    nt, ng = t.max(), g.max()
    if nt == 0 or ng == 0:
        return np.array([0, nt, ng, 0.0])
    kes = np.bincount(g * (nt + 1) + t, minlength=(ng + 1) * (nt + 1)).reshape(ng + 1, nt + 1)
    bir = kes.sum(1, keepdims=True) + kes.sum(0, keepdims=True) - kes
    iou = (kes / np.maximum(bir, 1))[1:, 1:]
    a, b = linear_sum_assignment(-iou)
    v = iou[a, b]
    v = v[v > esik]
    return np.array([len(v), nt - len(v), ng - len(v), v.sum()])


# ------------------------------------------------------------------ egitim
def egit(epok=60, yigin=8, isci=min(4, os.cpu_count() or 1)):
    o.tohumla()
    tr, dv = o.egitim_dogrulama_ayir(o.nusec_listesi("train"), 11)
    print(f"Cihaz: {CIHAZ} | egitim {len(tr)}, dogrulama {len(dv)} goruntu", flush=True)
    dv_veri = [(im, h > 0) for im, h in yukle(dv)]
    yk = torch.utils.data.DataLoader(
        Parcalar(yukle(tr)), yigin, shuffle=True, num_workers=isci, drop_last=True,
        pin_memory=CIHAZ == "cuda", persistent_workers=isci > 0)
    model = UNet().to(CIHAZ)
    kod = [p for n, p in model.named_parameters() if n.startswith("k")]
    coz = [p for n, p in model.named_parameters() if not n.startswith("k")]
    opt = torch.optim.AdamW([{"params": kod, "lr": 2e-4}, {"params": coz, "lr": 1e-3}],
                            weight_decay=1e-4)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, [2e-4, 1e-3], total_steps=epok * len(yk))
    olcek = torch.amp.GradScaler(CIHAZ, enabled=CIHAZ == "cuda")
    en_iyi, gecmis, t0 = 0.0, [], time.time()
    o.MODEL.mkdir(exist_ok=True)
    for ep in range(1, epok + 1):
        model.train()
        top = 0.0
        for x, y in yk:
            x, y = x.to(CIHAZ, non_blocking=True), y.to(CIHAZ, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(CIHAZ, enabled=CIHAZ == "cuda"):
                k = kayip(model(x), y)
            olcek.scale(k).backward()
            olcek.step(opt)
            olcek.update()
            plan.step()
            top += k.item()
        model.eval()
        s = sum(piksel_say(olasilik(model, im, tta=False)[1:].sum(0) > 0.5, g) for im, g in dv_veri)
        m = piksel_olcut(s)
        gecmis.append({"epok": ep, "kayip": top / len(yk), "dog_dice": m["dice"], "dog_iou": m["iou"]})
        if m["dice"] > en_iyi:
            en_iyi = m["dice"]
            torch.save(model.state_dict(), AGIRLIK)
        print(f"epok {ep:3d}/{epok} kayip {top / len(yk):.4f} dog_dice {m['dice']:.4f} "
              f"en_iyi {en_iyi:.4f} sure {time.time() - t0:.0f}s", flush=True)
    d = o.SONUC / "nusec"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "egitim_gecmisi.csv", "w", newline="") as f:
        w = csv.DictWriter(f, gecmis[0].keys())
        w.writeheader()
        w.writerows(gecmis)
    o.json_yaz(d / "egitim_bilgisi.json", {
        "epok": epok, "yigin": yigin, "egitim": len(tr), "dogrulama": len(dv),
        "en_iyi_epok": max(gecmis, key=lambda g: g["dog_dice"])["epok"],
        "en_iyi_dog_dice": en_iyi, "sure_sn": time.time() - t0, "cihaz": CIHAZ,
        "parametre": sum(p.numel() for p in model.parameters())})


def cizim(im, et, renk=(0, 255, 0)):
    c = im.copy()
    c[find_boundaries(et, mode="inner")] = renk
    return c


def test():
    model = model_yukle()
    d = o.SONUC / "nusec"
    satir, ps, ns = [], 0, 0
    for g_yol, m_yol in o.nusec_listesi("test"):
        im, g = o.oku(g_yol), o.nusec_maske(m_yol)
        t = nesnelere_ayir(olasilik(model, im))
        p, n = piksel_say(t > 0, g > 0), nesne_say(t, g)
        ps, ns = ps + p, ns + n
        ad = g_yol.name.split(".")[0]
        tp, fp, fn, _ = n
        satir.append({"goruntu": ad, **piksel_olcut(p), "nesne_f1": 2 * tp / max(2 * tp + fp + fn, 1),
                      "gercek_cekirdek": int(tp + fn), "tahmin_cekirdek": int(tp + fp)})
        o.yaz(d / "tahminler" / f"{ad}.png",
              np.hstack([im, cizim(im, g), cizim(im, t, (255, 255, 0))]))
    tp, fp, fn, it = (float(v) for v in ns)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    sq = it / max(tp, 1)
    ozet = {"piksel": piksel_olcut(ps),
            "goruntu_ort_dice": float(np.mean([s["dice"] for s in satir])),
            "goruntu_std_dice": float(np.std([s["dice"] for s in satir])),
            "nesne": {"TP": int(tp), "FP": int(fp), "FN": int(fn), "precision": tp / max(tp + fp, 1),
                      "recall": tp / max(tp + fn, 1), "f1": f1, "sq": sq, "pq": f1 * sq}}
    with open(d / "test_goruntu_bazli.csv", "w", newline="") as f:
        w = csv.DictWriter(f, satir[0].keys())
        w.writeheader()
        w.writerows(satir)
    o.json_yaz(d / "test_sonuclari.json", ozet)
    print("NuSeC test:", ozet, flush=True)
    return ozet


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("islem", choices=["egit", "test"])
    a.add_argument("--epok", type=int, default=60)
    k = a.parse_args()
    egit(k.epok) if k.islem == "egit" else test()
