"""Ortak ayarlar ve veri okuma fonksiyonlari."""
import json
import os
import random
from pathlib import Path

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2
import numpy as np

KOK = Path(__file__).resolve().parent
VERI = KOK / "data" / "raw" / "Ankara University Datasets"
NUSEC = VERI / "NuSeC"
MIDESEC = VERI / "MiDeSeC"
SONUC = KOK / "sonuclar"
MODEL = KOK / "modeller"
SEED = 42


def tohumla(seed=SEED):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def oku(yol, bayrak=cv2.IMREAD_COLOR):
    """Goruntu okur (Turkce karakterli yollarda da calisir); renkliler RGB doner."""
    veri = np.fromfile(str(yol), dtype=np.uint8)
    im = cv2.imdecode(veri, bayrak)
    if im is None:
        raise IOError(f"Goruntu okunamadi: {yol}")
    if im.ndim == 3:
        im = cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2RGB)
    return im


def yaz(yol, rgb):
    yol = Path(yol)
    yol.parent.mkdir(parents=True, exist_ok=True)
    im = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) if rgb.ndim == 3 else rgb
    cv2.imencode(yol.suffix, im)[1].tofile(str(yol))


def json_yaz(yol, nesne):
    yol = Path(yol)
    yol.parent.mkdir(parents=True, exist_ok=True)
    yol.write_text(json.dumps(nesne, indent=2, ensure_ascii=False), encoding="utf-8")


def nusec_listesi(bolum):
    """bolum: 'train' | 'test' -> [(goruntu yolu, maske yolu)]"""
    d = NUSEC / f"{bolum} nuclei"
    m = NUSEC / f"mask of {bolum} nuclei"
    liste = [(p, m / p.name) for p in sorted(d.glob("*.tif"))]
    if not liste:
        raise FileNotFoundError(f"NuSeC verisi bulunamadi: {d}")
    return liste


def nusec_maske(yol):
    """Her cekirdegin ayri numara tasidigi (0 = arka plan) int32 maske."""
    return np.rint(oku(yol, cv2.IMREAD_UNCHANGED)).astype(np.int32)


def midesec_listesi(bolum):
    d = MIDESEC / f"{bolum} images"
    liste = [(p, p.with_suffix(".csv")) for p in sorted(d.glob("*.bmp"))]
    if not liste:
        raise FileNotFoundError(f"MiDeSeC verisi bulunamadi: {d}")
    return liste


def midesec_kutular(csv_yolu, boyut=1024):
    """CSV'deki her satir bir mitoz poligonudur (x1,y1,x2,y2,...). xyxy kutu doner."""
    kutular = []
    for satir in Path(csv_yolu).read_text(errors="replace").splitlines():
        v = [float(s) for s in satir.split(",") if s.strip() and s.strip().lower() != "nan"]
        if len(v) < 6:
            continue
        p = np.array(v[: len(v) // 2 * 2]).reshape(-1, 2)
        x1, y1 = p.min(0)
        x2, y2 = p.max(0)
        kutular.append([x1, y1, x2, y2])
    return np.clip(np.array(kutular, dtype=np.float32).reshape(-1, 4), 0, boyut)


def egitim_dogrulama_ayir(liste, n_dogrulama, seed=SEED):
    """Resmi test kumesine dokunmadan egitim listesinden dogrulama ayirir."""
    idx = np.random.RandomState(seed).permutation(len(liste))
    dog = set(idx[:n_dogrulama].tolist())
    return ([v for i, v in enumerate(liste) if i not in dog],
            [v for i, v in enumerate(liste) if i in dog])
