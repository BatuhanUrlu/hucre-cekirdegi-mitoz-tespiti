"""YOLO hatalarinin ek incelemesi: kacirma mi, kutu yerlesimi mi?

Ayni guven esigiyle, farkli IoU eslesme sinirlarinda test olcumleri.
Veri seti gerekir: python ek_analiz.py
"""
import ortak as o
import yolo_midesec as y

if __name__ == "__main__":
    model, esik = y.model_yukle(), y.guven_esigi()
    tah = [(y.tahmin(model, o.oku(g), 0.001), o.midesec_kutular(c)) for g, c in o.midesec_listesi("test")]
    sonuc = {f"IoU_{i}": y.olcut(tah, esik, i) for i in (0.5, 0.4, 0.3)}
    o.json_yaz(o.SONUC / "midesec" / "ek_analiz.json", sonuc)
    for k, v in sonuc.items():
        print(k, v)
