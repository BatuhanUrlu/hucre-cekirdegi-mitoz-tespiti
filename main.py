"""Final odevi ana programi.

    python main.py egit                      iki modeli de egitir
    python main.py test                      test kumelerinde olcer
    python main.py tahmin GORUNTU            yeni goruntude iki modeli calistirir
    python main.py hepsi                     egit + test
"""
import argparse
from pathlib import Path

import ortak as o
import unet_nusec
import yolo_midesec


def tahmin(yol):
    yol = Path(yol)
    if not yol.is_file():
        raise SystemExit(f"Dosya bulunamadi: {yol}")
    im = o.oku(yol)
    et = unet_nusec.nesnelere_ayir(unet_nusec.olasilik(unet_nusec.model_yukle(), im))
    kutu = yolo_midesec.tahmin(yolo_midesec.model_yukle(), im, yolo_midesec.guven_esigi())
    ad = yol.name.split(".")[0]
    c = o.SONUC / "yeni_tahminler"
    o.yaz(c / f"{ad}_cekirdek.png", unet_nusec.cizim(im, et))
    o.yaz(c / f"{ad}_mitoz.png", yolo_midesec.cizim(im, kutu))
    print(f"Cekirdek sayisi: {et.max()} | Mitoz sayisi: {len(kutu)}")
    print(f"Cikti klasoru: {c}")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("islem", choices=["egit", "test", "tahmin", "hepsi"])
    a.add_argument("goruntu", nargs="?")
    k = a.parse_args()
    if k.islem == "tahmin":
        if not k.goruntu:
            a.error("tahmin icin goruntu yolu gerekli")
        return tahmin(k.goruntu)
    if k.islem in ("egit", "hepsi"):
        unet_nusec.egit()
        yolo_midesec.egit()
    if k.islem in ("test", "hepsi"):
        unet_nusec.test()
        yolo_midesec.test()


if __name__ == "__main__":
    main()
