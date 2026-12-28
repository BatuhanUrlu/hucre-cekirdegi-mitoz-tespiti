"""MiDeSeC mitoz tespiti: gelistirilmis YOLO11.

yolo_midesec.py'deki ilk surume gore farklar:
- Serbest acili dondurme yerine 90 derecelik dondurme (kutular buyumez)
- Model boyutu ve guven esigi, 35 egitim goruntusunun tamaminda 5 katli capraz
  dogrulama ile secilir (ilk surumde esik yalnizca 7 goruntuyle secilmisti)
- Son model 35 egitim goruntusunun tamamiyla egitilir
- Tahminde goruntunun 4 yonu birlestirilir
Test goruntuleri hicbir secimde kullanilmaz, yalnizca en sonda olculur.

    python yolo_gelismis.py            capraz dogrulama + son egitim + test
    python yolo_gelismis.py --deneme   birkac goruntuyle hizli calisma kontrolu
"""
import argparse
import csv
import json
import shutil
import time

import numpy as np
import torch

import ortak as o
import yolo_midesec as y

AGIRLIK = o.MODEL / "yolo_midesec_gelismis.pt"
CIKTI = o.SONUC / "midesec_gelismis"
CALISMA = o.KOK / "data" / "yolo_gelismis"
ADAYLAR = ["yolo11s.pt", "yolo11m.pt"]
YON = 4


# ------------------------------------------------------------- donusumler
def kutu_dondur(k, kez, n):
    """np.rot90(goruntu, kez) ile ayni donusumu n x n goruntudeki kutulara uygular."""
    k = k.copy()
    for _ in range(kez % 4):
        yeni = k.copy()
        yeni[:, 0], yeni[:, 1] = k[:, 1], n - k[:, 2]
        yeni[:, 2], yeni[:, 3] = k[:, 3], n - k[:, 0]
        k = yeni
    return k


def birlestir(kutular, uye, iou_esik=0.5, en_cok=400):
    """Farkli yonlerden gelen kutulari guven agirlikli ortalamayla birlestirir."""
    if not len(kutular):
        return np.zeros((0, 5), np.float32)
    k = np.array(kutular, np.float64).reshape(-1, 5)
    k = k[np.argsort(-k[:, 4], kind="stable")][:en_cok]   # goruntude en fazla 7 mitoz var
    kume, uyeler = np.zeros((len(k), 5)), []
    for b in k:
        n = len(uyeler)
        if n:
            iou = y.iou_matrisi(b[None], kume[:n])[0]
            j = int(iou.argmax())
            if iou[j] > iou_esik:
                uyeler[j].append(b)
                a = np.array(uyeler[j])
                kume[j, :4] = np.average(a[:, :4], axis=0, weights=a[:, 4])
                continue
        kume[n] = b
        uyeler.append([b])
    kume = kume[:len(uyeler)]
    kume[:, 4] = [min(sum(b[4] for b in u) / uye, 1.0) for u in uyeler]
    return kume.astype(np.float32)


def tahmin(model, im, guven):
    """Kare goruntunun 4 yonunde tahmin yapip birlestirir -> N x 5."""
    if im.shape[0] != im.shape[1]:
        return y.tahmin(model, im, guven)
    n, hepsi = im.shape[0], []
    for kez in range(YON):
        k = y.tahmin(model, np.ascontiguousarray(np.rot90(im, kez)), min(guven, 0.01))
        hepsi.extend(kutu_dondur(k, 4 - kez, n))
    k = birlestir(hepsi, YON)
    return k[k[:, 4] >= guven]


# ------------------------------------------------------------------ egitim
def veri_yaz(ad, liste):
    """Her parcayi duz ve 90 derece donuk yazar; yansitmalarla 8 yonun tamami olusur."""
    d = CALISMA / ad
    if d.exists():
        shutil.rmtree(d)
    (d / "images").mkdir(parents=True)
    (d / "labels").mkdir(parents=True)
    P = y.PARCA
    for g, c in liste:
        im, k = o.oku(g), o.midesec_kutular(c)
        alan = (k[:, 2] - k[:, 0]) * (k[:, 3] - k[:, 1])
        for yy in y.baslangiclar(im.shape[0]):
            for xx in y.baslangiclar(im.shape[1]):
                q = np.clip(k - [xx, yy, xx, yy], 0, P)
                gor = (q[:, 2] - q[:, 0]) * (q[:, 3] - q[:, 1]) / np.maximum(alan, 1)
                q = q[gor > 0.5]
                for kez in (0, 1):
                    r = kutu_dondur(q, kez, P)
                    isim = f"{g.stem}_{yy}_{xx}_{kez}"
                    o.yaz(d / "images" / f"{isim}.png",
                          np.ascontiguousarray(np.rot90(im[yy:yy + P, xx:xx + P], kez)))
                    (d / "labels" / f"{isim}.txt").write_text("\n".join(
                        f"0 {(a + e) / 2 / P:.6f} {(b + f) / 2 / P:.6f} {(e - a) / P:.6f} {(f - b) / P:.6f}"
                        for a, b, e, f in r))
    yaml = d / "veri.yaml"
    yaml.write_text(f"path: {d.as_posix()}\ntrain: images\nval: images\nnames:\n  0: mitoz\n",
                    encoding="utf-8")
    return yaml


def model_egit(ad, liste, taban, epok, boyut):
    """Sabit epok sayisiyla egitir ve son agirliklari doner (secim icin veri harcanmaz)."""
    from ultralytics import YOLO
    o.MODEL.mkdir(exist_ok=True)
    yaml = veri_yaz(ad, liste)
    m = YOLO(str(o.MODEL / taban))
    m.train(data=str(yaml), epochs=epok, imgsz=boyut, batch=16, workers=2, val=False, plots=False, verbose=False,
            device=0 if torch.cuda.is_available() else "cpu", seed=o.SEED, single_cls=True, cos_lr=True,
            project=str(CALISMA / "egitim"), name=ad, exist_ok=True,
            degrees=0, flipud=0.5, fliplr=0.5, scale=0.25, translate=0.1,
            hsv_h=0.02, hsv_s=0.5, hsv_v=0.3, mosaic=1.0, close_mosaic=max(1, epok // 4))
    son = CALISMA / "egitim" / ad / "weights" / "last.pt"
    shutil.rmtree(CALISMA / ad)
    return son


def esik_sec(tah):
    adaylar = np.round(np.arange(0.02, 0.91, 0.01), 2)
    f1 = np.array([y.olcut(tah, e)["f1"] for e in adaylar])
    return float(np.median(adaylar[f1 >= f1.max() - 1e-9]))


def ap_ozet(tah):
    ap = [y.ortalama_kesinlik(tah, i)[0] for i in np.arange(0.5, 0.96, 0.05)]
    return {"mAP50": ap[0], "mAP50_95": float(np.mean(ap))}


def capraz_dogrula(taban, liste, kat, epok, boyut):
    """Her goruntu, onu egitimde gormemis model tarafindan tahmin edilir."""
    parca = np.array_split(np.random.RandomState(o.SEED).permutation(len(liste)), kat)
    tah = []
    for i, dis in enumerate(parca):
        dis = set(dis.tolist())
        ad = f"{taban[:-3]}_kat{i + 1}"
        t0 = time.time()
        m = y.model_yukle(model_egit(ad, [v for j, v in enumerate(liste) if j not in dis], taban, epok, boyut))
        tah += [(tahmin(m, o.oku(liste[j][0]), 0.001), o.midesec_kutular(liste[j][1])) for j in sorted(dis)]
        print(f"### {ad} bitti: {(time.time() - t0) / 60:.1f} dk", flush=True)
    e = esik_sec(tah)
    s = {"model": taban, **ap_ozet(tah), "guven_esigi": e, **y.olcut(tah, e)}
    print("### Capraz dogrulama:", s, flush=True)
    return s


# -------------------------------------------------------------------- test
def guven_esigi():
    return json.loads((CIKTI / "egitim_bilgisi.json").read_text(encoding="utf-8"))["guven_esigi"]


def model_yukle():
    return y.model_yukle(AGIRLIK)


def test(liste=None, cikti=None):
    cikti = cikti or CIKTI
    model = model_yukle()
    esik = json.loads((cikti / "egitim_bilgisi.json").read_text(encoding="utf-8"))["guven_esigi"]
    tah, satir = [], []
    for g_yol, c in liste or o.midesec_listesi("test"):
        im, g = o.oku(g_yol), o.midesec_kutular(c)
        t = tahmin(model, im, 0.001)
        tah.append((t, g))
        satir.append({"goruntu": g_yol.stem, **y.olcut([(t, g)], esik)})
        o.yaz(cikti / "tahminler" / f"{g_yol.stem}.png", y.cizim(im, t[t[:, 4] >= esik], g))
    _, rec, pre = y.ortalama_kesinlik(tah, 0.5)
    np.savetxt(cikti / "pr_egrisi.csv", np.c_[rec, pre], delimiter=",", header="recall,precision", comments="")
    ozet = {"guven_esigi": esik, **ap_ozet(tah), **y.olcut(tah, esik), "IoU_0.3": y.olcut(tah, esik, 0.3),
            "goruntu": len(tah), "mitoz": sum(len(g) for _, g in tah)}
    with open(cikti / "test_goruntu_bazli.csv", "w", newline="") as f:
        w = csv.DictWriter(f, satir[0].keys())
        w.writeheader()
        w.writerows(satir)
    o.json_yaz(cikti / "test_sonuclari.json", ozet)
    print("### MiDeSeC test (gelistirilmis):", ozet, flush=True)
    return ozet


def hepsi(deneme=False):
    o.tohumla()
    tr, te, kat, epok, boyut, adaylar, cikti = o.midesec_listesi("train"), None, 5, 40, y.GIRIS, ADAYLAR, CIKTI
    if deneme:
        tr, te, kat, epok, boyut, adaylar = tr[:4], o.midesec_listesi("test")[:2], 2, 1, 320, ADAYLAR[:1]
        cikti = o.SONUC / "deneme_gelismis"
    t0 = time.time()
    cv = [capraz_dogrula(a, tr, kat, epok, boyut) for a in adaylar]
    en = max(cv, key=lambda s: s["mAP50"])
    print("### Secilen model:", en["model"], flush=True)
    son = model_egit("son_model", tr, en["model"], epok, boyut)
    shutil.copy(son, AGIRLIK)
    o.json_yaz(cikti / "egitim_bilgisi.json", {
        "model": en["model"], "epok": epok, "kat": kat, "egitim_goruntu": len(tr),
        "guven_esigi": en["guven_esigi"], "capraz_dogrulama": cv, "sure_sn": time.time() - t0})
    test(te, cikti)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--deneme", action="store_true")
    hepsi(a.parse_args().deneme)
