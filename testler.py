"""Olcum ve veri fonksiyonlarinin bilinen cevaplarla kontrolu: python testler.py"""
import numpy as np

import ortak as o
import unet_nusec as u
import yolo_midesec as y

# Gercek maske kendisiyle karsilastirilinca tum olcutler 1 olmali
g = o.nusec_maske(o.nusec_listesi("test")[0][1])
n = u.nesne_say(g, g)
assert n[0] == len(np.unique(g)) - 1 and n[1] == n[2] == 0 and np.isclose(n[3], n[0])
assert u.piksel_olcut(u.piksel_say(g > 0, g > 0))["dice"] == 1
# Elle hesaplanan ornek: 100 px gercek, 50 px'i bulunmus -> Dice 2/3, IoU 1/2
a = np.zeros((20, 20), int); a[:10, :10] = 1
b = np.zeros((20, 20), int); b[:5, :10] = 1
m = u.piksel_olcut(u.piksel_say(b > 0, a > 0))
assert np.isclose(m["dice"], 2 / 3) and np.isclose(m["iou"], 0.5)
assert u.nesne_say(b, a)[0] == 0  # IoU tam 0.5, esik "buyuktur"
# Ideal olasilik haritasindan cekirdekler geri elde edilebilmeli
h = u.hedef_uret(g)
r = u.nesne_say(u.nesnelere_ayir(np.stack([h == i for i in range(3)]).astype(np.float32)), g)
print("Ideal girdide nesne F1 ust siniri:", round(2 * r[0] / (2 * r[0] + r[1] + r[2]), 3))
assert 2 * r[0] / (2 * r[0] + r[1] + r[2]) > 0.9
# Tespit: 1 dogru, 1 tekrar, 1 yanlis; 2 gercek
G = np.array([[0, 0, 10, 10], [50, 50, 60, 60]], np.float32)
T = np.array([[0, 0, 10, 10, .9], [1, 0, 10, 10, .8], [80, 80, 90, 90, .7]], np.float32)
m = y.olcut([(T, G)], 0.5)
assert (m["TP"], m["FP"], m["FN"]) == (1, 2, 1)
assert np.isclose(y.ortalama_kesinlik([(T, G)], 0.5)[0], 0.5)
assert np.isclose(y.ortalama_kesinlik([(np.c_[G, [.9, .8]], G)], 0.5)[0], 1)
assert sum(len(o.midesec_kutular(c)) for b in ("train", "test") for _, c in o.midesec_listesi(b)) == 163
print("Tum kontroller gecti.")
