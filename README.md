# Hücre çekirdeği ve mitoz tespiti

Üniversite final ödevim. Meme kanseri doku görüntülerinde iki iş yapıyor:

- NuSeC veri setinde **U-Net** ile hücre çekirdeklerini ayırıyor.
- MiDeSeC veri setinde **YOLO11s** ile bölünen hücreleri (mitoz) buluyor.

Ders projesi, tıbbi amaçla kullanılamaz.

## Sonuçlar

| Çekirdek (U-Net) | |
|---|---|
| Dice | 0,795 |
| IoU | 0,660 |
| F1 | 0,785 |

| Mitoz (YOLO) | |
|---|---|
| Bulunan | 13 / 48 |
| Yanlış alarm | 2 |
| Kesinlik | 0,867 |
| Duyarlılık | 0,271 |
| mAP50 | 0,529 |

Çekirdek kısmı fena değil ama mitoz kısmı zayıf. Model "mitoz" dediğinde genelde haklı, fakat çoğunu kaçırıyor. Eğitimde sadece 93 mitoz vardı.

## Nasıl yaptım

- **U-Net:** Kodlayıcı olarak hazır eğitilmiş ResNet34 kullandım. Model arka planı, çekirdeği ve çekirdek sınırını ayrı ayrı tahmin ediyor. Bitişik çekirdekleri watershed ile ayırdım.
- **YOLO:** Mitozlar çok küçük olduğu için 1024x1024 görüntüleri 512x512 parçalara böldüm, sonra tahminleri birleştirdim. Güven eşiğini (0,42) doğrulama görüntülerinde seçtim.

Eğitimi Colab'da yaptım. Bütün ölçümler `sonuclar/` klasöründe.

## Çalıştırma

[Veri setini](https://www.kaggle.com/datasets/sonianmty/nusec-and-midesec) indirip `data/raw` içine aç (`data/raw/Ankara University Datasets/NuSeC` ve `.../MiDeSeC`).

```
pip install -r requirements.txt
python main.py egit
python main.py test
python main.py tahmin goruntu.bmp
```

Veri setini, görüntüleri ve eğitilmiş modelleri lisans net olmadığı için koymadım, bu yüzden önce `egit` çalışmalı. Colab için `NuSeC_MiDeSeC_Colab.ipynb` var.

`yolo_gelismis.py` mitoz sonucunu iyileştirmek için bir deneme, yukarıdaki sayılar ondan gelmiyor.

## Eksikler

- NuSeC'te aynı hastaların başka görüntüleri eğitimde de var, yeni hastalarda sonuç daha düşük olabilir.
- Mitoz testi küçük (48 mitoz), birkaç tespit sonucu çok değiştirir.

Veri seti makaleleri: [NuSeC](https://arxiv.org/abs/2507.14272), [MiDeSeC](https://arxiv.org/abs/2507.14271)
