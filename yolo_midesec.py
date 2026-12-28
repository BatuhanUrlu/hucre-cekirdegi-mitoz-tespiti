"""MiDeSeC mitoz tespiti: YOLO11.

Mitozlar 1024x1024 goruntude kucuk oldugu icin goruntuler ortusen 512x512
parcalara bolunur; tahminde parcalar NMS ile birlestirilir.

    python yolo_midesec.py egit
    python yolo_midesec.py test
"""
import argparse
import csv
import os
import shutil
import time

import cv2
import numpy as np
import torch
from torchvision.ops import nms

import ortak as o

AGIRLIK = o.MODEL / "yolo_midesec.pt"
YOLO_VERI = o.KOK / "data" / "yolo"
PARCA, ADIM, GIRIS = 512, 256, 640
IOU_ESLESME = 0.5


def baslangiclar(n):
    if n <= PARCA:
        return [0]
    return sorted(set(list(range(0, n - PARCA, ADIM)) + [n - PARCA]))


def veri_hazirla():
    """Poligonlari kutuya cevirir, parcalari YOLO bicimiyle diske yazar."""
    if YOLO_VERI.exists():
        shutil.rmtree(YOLO_VERI)
    tr, dv = o.egitim_dogrulama_ayir(o.midesec_listesi("train"), 7)
    bilgi = {}
    for ad, liste in [("train", tr), ("val", dv)]:
        (YOLO_VERI / "images" / ad).mkdir(parents=True)
        (YOLO_VERI / "labels" / ad).mkdir(parents=True)
        n_p = n_k = n_m = 0
        for g, c in liste:
            im, k = o.oku(g), o.midesec_kutular(c)
            n_m += len(k)
            alan = (k[:, 2] - k[:, 0]) * (k[:, 3] - k[:, 1])
            for y in baslangiclar(im.shape[0]):
                for x in baslangiclar(im.shape[1]):
                    q = np.clip(k - [x, y, x, y], 0, PARCA)
                    gorunen = (q[:, 2] - q[:, 0]) * (q[:, 3] - q[:, 1]) / np.maximum(alan, 1)
                    q = q[gorunen > 0.5]      # yarisindan cogu gorunen mitozlar
                    isim = f"{g.stem}_{y}_{x}"
                    o.yaz(YOLO_VERI / "images" / ad / f"{isim}.png", im[y:y + PARCA, x:x + PARCA])
                    satir = [f"0 {(a + c_) / 2 / PARCA:.6f} {(b + d) / 2 / PARCA:.6f} "
                             f"{(c_ - a) / PARCA:.6f} {(d - b) / PARCA:.6f}" for a, b, c_, d in q]
                    (YOLO_VERI / "labels" / ad / f"{isim}.txt").write_text("\n".join(satir))
                    n_p, n_k = n_p + 1, n_k + len(q)
        bilgi[ad] = {"goruntu": len(liste), "mitoz": n_m, "parca": n_p, "parcadaki_kutu": n_k}
    yaml = YOLO_VERI / "midesec.yaml"
    yaml.write_text(f"path: {YOLO_VERI.as_posix()}\ntrain: images/train\nval: images/val\n"
                    "names:\n  0: mitoz\n", encoding="utf-8")
    print("YOLO verisi:", bilgi, flush=True)
    return yaml, bilgi


def egit(epok=120, yigin=16, isci=min(4, os.cpu_count() or 1), model_adi="yolo11s.pt"):
    from ultralytics import YOLO
    yaml, bilgi = veri_hazirla()
    o.MODEL.mkdir(exist_ok=True)
    t0 = time.time()
    m = YOLO(str(o.MODEL / model_adi))
    m.train(data=str(yaml), epochs=epok, patience=40, imgsz=GIRIS, batch=yigin, workers=isci,
            device=0 if torch.cuda.is_available() else "cpu", seed=o.SEED, deterministic=True,
            project=str(o.SONUC / "midesec"), name="egitim", exist_ok=True, single_cls=True,
            degrees=180, flipud=0.5, fliplr=0.5, scale=0.3, translate=0.1,
            hsv_h=0.02, hsv_s=0.4, hsv_v=0.25, mosaic=1.0, close_mosaic=20, verbose=False)
    shutil.copy(m.trainer.best, AGIRLIK)
    # Guven esigi yalnizca dogrulama goruntulerinde secilir, test kumesi kullanilmaz
    _, dv = o.egitim_dogrulama_ayir(o.midesec_listesi("train"), 7)
    model = model_yukle()
    tah = [(tahmin(model, o.oku(g), 0.01), o.midesec_kutular(c)) for g, c in dv]
    adaylar = np.round(np.arange(0.05, 0.91, 0.01), 2)
    f1 = np.array([olcut(tah, e)["f1"] for e in adaylar])
    # En iyi F1'i veren esiklerin ortancasi: tek bir uc degere bagli kalmamak icin
    esik = float(np.median(adaylar[f1 >= f1.max() - 1e-9]))
    o.json_yaz(o.SONUC / "midesec" / "egitim_bilgisi.json", {
        "model": model_adi, "epok": epok, "tamamlanan_epok": m.trainer.epoch + 1,
        "yigin": yigin, "sure_sn": time.time() - t0, "veri": bilgi,
        "guven_esigi": esik, "dogrulama": olcut(tah, esik)})
    print("Secilen guven esigi:", esik, flush=True)


def model_yukle(yol=AGIRLIK):
    from ultralytics import YOLO
    if not yol.exists():
        raise FileNotFoundError(f"Model yok: {yol}. Once 'python main.py egit' calistirin.")
    return YOLO(str(yol))


def guven_esigi():
    import json
    y = o.SONUC / "midesec" / "egitim_bilgisi.json"
    return json.loads(y.read_text(encoding="utf-8"))["guven_esigi"] if y.exists() else 0.25


def tahmin(model, im, guven):
    """Tam goruntude parcali tahmin -> N x 5 (x1, y1, x2, y2, guven)."""
    H, W = im.shape[:2]
    konum = [(y, x) for y in baslangiclar(H) for x in baslangiclar(W)]
    # Ultralytics numpy girdiyi BGR bekler
    parca = [cv2.cvtColor(im[y:y + PARCA, x:x + PARCA], cv2.COLOR_RGB2BGR) for y, x in konum]
    kut = []
    for (y, x), p, r in zip(konum, parca, model.predict(parca, imgsz=GIRIS, conf=guven, verbose=False)):
        h, w = p.shape[:2]
        for a, b, c, d, s in np.c_[r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()]:
            # Parcanin ic kenarina degen kutular kesiktir; ortusen parca tamamini gorur
            if (a < 2 and x > 0) or (b < 2 and y > 0) or (c > w - 2 and x + w < W) or (d > h - 2 and y + h < H):
                continue
            kut.append([a + x, b + y, c + x, d + y, s])
    k = np.array(kut, np.float32).reshape(-1, 5)
    if len(k):
        k = k[nms(torch.from_numpy(k[:, :4]), torch.from_numpy(k[:, 4]), 0.4).numpy()]
    return k


def iou_matrisi(a, b):
    sol = np.maximum(a[:, None, :2], b[None, :, :2])
    sag = np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    kes = np.clip(sag - sol, 0, None).prod(2)
    al = lambda k: (k[:, 2] - k[:, 0]) * (k[:, 3] - k[:, 1])
    return kes / np.maximum(al(a)[:, None] + al(b)[None] - kes, 1e-6)


def esle(t, g, iou_esik=IOU_ESLESME):
    """Guvene gore sirali acgozlu eslestirme; her tahmin icin TP mi?"""
    t = t[np.argsort(-t[:, 4])]
    tp, alinan = np.zeros(len(t), bool), set()
    if len(g) and len(t):
        iou = iou_matrisi(t, g)
        for i in range(len(t)):
            for j in np.argsort(-iou[i]):
                if iou[i, j] < iou_esik:
                    break
                if j not in alinan:
                    alinan.add(j)
                    tp[i] = True
                    break
    return t, tp


def olcut(tah, esik, iou_esik=IOU_ESLESME):
    tp = fp = fn = 0
    for t, g in tah:
        _, e = esle(t[t[:, 4] >= esik], g, iou_esik)
        tp, fp, fn = tp + int(e.sum()), fp + int((~e).sum()), fn + len(g) - int(e.sum())
    return {"TP": tp, "FP": fp, "FN": fn, "precision": tp / max(tp + fp, 1),
            "recall": tp / max(tp + fn, 1), "f1": 2 * tp / max(2 * tp + fp + fn, 1)}


def ortalama_kesinlik(tah, iou_esik):
    """AP (tum noktalar yontemi) ve precision-recall egrisi."""
    s, e = [], []
    for t, g in tah:
        t, tp = esle(t, g, iou_esik)
        s.append(t[:, 4])
        e.append(tp)
    s, e = np.concatenate(s), np.concatenate(e)
    e = e[np.argsort(-s, kind="stable")]
    n = sum(len(g) for _, g in tah)
    rec = np.cumsum(e) / max(n, 1)
    pre = np.cumsum(e) / np.arange(1, len(e) + 1)
    r = np.r_[0, rec, 1]
    p = np.maximum.accumulate(np.r_[1, pre, 0][::-1])[::-1]
    return float(np.sum(np.diff(r) * p[1:])), rec, pre


def cizim(im, t, g=None):
    c = im.copy()
    if g is not None:
        for k in g:
            a, b, x, y = (int(round(float(v))) for v in k[:4])
            cv2.rectangle(c, (a - 5, b - 5), (x + 5, y + 5), (0, 200, 0), 2)
    for k in t:
        a, b, x, y = (int(round(float(v))) for v in k[:4])
        cv2.rectangle(c, (a, b), (x, y), (255, 0, 0), 2)
        cv2.putText(c, f"{k[4]:.2f}", (a, max(b - 8, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    return c


def test():
    model, esik = model_yukle(), guven_esigi()
    d = o.SONUC / "midesec"
    tah, satir = [], []
    for g_yol, c in o.midesec_listesi("test"):
        im, g = o.oku(g_yol), o.midesec_kutular(c)
        t = tahmin(model, im, 0.001)
        tah.append((t, g))
        satir.append({"goruntu": g_yol.stem, **olcut([(t, g)], esik)})
        o.yaz(d / "tahminler" / f"{g_yol.stem}.png", cizim(im, t[t[:, 4] >= esik], g))
    ap = [ortalama_kesinlik(tah, i)[0] for i in np.arange(0.5, 0.96, 0.05)]
    _, rec, pre = ortalama_kesinlik(tah, 0.5)
    np.savetxt(d / "pr_egrisi.csv", np.c_[rec, pre], delimiter=",", header="recall,precision", comments="")
    ozet = {"guven_esigi": esik, "mAP50": ap[0], "mAP50_95": float(np.mean(ap)), **olcut(tah, esik),
            "goruntu": len(tah), "mitoz": sum(len(g) for _, g in tah)}
    with open(d / "test_goruntu_bazli.csv", "w", newline="") as f:
        w = csv.DictWriter(f, satir[0].keys())
        w.writeheader()
        w.writerows(satir)
    o.json_yaz(d / "test_sonuclari.json", ozet)
    print("MiDeSeC test:", ozet, flush=True)
    return ozet


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("islem", choices=["egit", "test"])
    a.add_argument("--epok", type=int, default=120)
    k = a.parse_args()
    egit(k.epok) if k.islem == "egit" else test()
