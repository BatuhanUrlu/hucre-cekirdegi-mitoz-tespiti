# Hücre çekirdeği bölütleme ve mitoz tespiti

Meme kanseri doku görüntülerinde (H&E boyama) iki ayrı iş yapan bir üniversite final ödevi:

1. **Çekirdek bölütleme:** NuSeC veri setinde U-Net ile hücre çekirdeklerini bulup birbirinden ayırır.
2. **Mitoz tespiti:** MiDeSeC veri setinde YOLO11 ile bölünen hücreleri kutu içine alır.

Çekirdek bölütleme makul çalışıyor. Mitoz tespiti ise zayıf: test kümesindeki 48 mitozdan yalnızca 13'ünü buluyor. Ders projesidir, tıbbi amaçla kullanılamaz.

## Veri

- İndirme: https://www.kaggle.com/datasets/sonianmty/nusec-and-midesec
- Makaleler: [NuSeC (arXiv:2507.14272)](https://arxiv.org/abs/2507.14272), [MiDeSeC (arXiv:2507.14271)](https://arxiv.org/abs/2507.14271)
- Lisans: Kaggle sayfasında "Other (specified in description)" yazıyor; açıklamada ise açık bir lisans yok, yalnızca makalelere atıf isteniyor. Bu yüzden veri setini, ondan üretilen görselleri ve eğitilmiş ağırlıkları bu depoya koymadım.

| | Eğitim | Doğrulama | Test |
|---|---|---|---|
| NuSeC (görüntü) | 64 | 11 | 25 |
| MiDeSeC (görüntü / mitoz) | 28 / 93 | 7 / 22 | 15 / 48 |

Doğrulama görüntüleri resmi eğitim kümesinden ayrıldı.

## Yöntem

**U-Net:** Kodlayıcısı ImageNet ön eğitimli ResNet34. Her piksel için arka plan, çekirdek içi ve çekirdek sınırı olmak üzere üç sınıf tahmin eder. Bitişik çekirdekler watershed ile ayrılır. Kayıp, ağırlıklı çapraz entropi ile Dice toplamıdır. 60 epok eğitildi.

**YOLO11s:** Mitozlar küçük olduğu için 1024x1024 görüntüler örtüşen 512x512 parçalara bölünür, tahminler NMS ile birleştirilir. Eğitim 120 epok için ayarlandı, erken durdurma ile 66 epokta bitti. Güven eşiği (0,42) yalnızca doğrulama görüntülerinde seçildi.

Eğitim Google Colab'da Tesla T4 ile yapıldı.

## Sonuçlar (test kümesi)

**Çekirdek bölütleme** (`sonuclar/nusec/test_sonuclari.json`)

| Ölçüt | Değer |
|---|---|
| Dice (piksel) | 0,795 |
| IoU (piksel) | 0,660 |
| Nesne F1 (IoU > 0,5) | 0,785 |
| Panoptik kalite (PQ) | 0,626 |

Görüntü başına Dice 0,648 ile 0,880 arasında değişiyor (`test_goruntu_bazli.csv`).

**Mitoz tespiti** (`sonuclar/midesec/test_sonuclari.json`)

| Ölçüt | Değer |
|---|---|
| Bulunan mitoz | 13 / 48 |
| Kaçırılan mitoz | 35 |
| Yanlış alarm | 2 |
| Duyarlılık (recall) | 0,271 |
| Kesinlik (precision) | 0,867 |
| F1 | 0,413 |
| mAP50 | 0,529 |
| mAP50-95 | 0,202 |

Model az yanlış alarm veriyor ama mitozların çoğunu kaçırıyor; 15 test görüntüsünün 8'inde hiçbir mitozu doğru bulamadı. Eşleşme sınırını IoU 0,5'ten 0,3'e gevşetince bulunan sayısı yalnızca 15'e çıkıyor (`ek_analiz.json`). Yani asıl sorun kutuların yeri değil, mitozların kaçırılması.

## Çalıştırma

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Ekran kartı kullanılacaksa PyTorch'un uygun CUDA sürümü ayrıca kurulmalıdır. Veri setini `data/raw` içine açın; yollar `data/raw/Ankara University Datasets/NuSeC` ve `.../MiDeSeC` olmalı.

```
python testler.py                  # ölçüm fonksiyonlarının kontrolü (veri gerekir)
python main.py egit                # iki modeli eğitir, modeller/ içine kaydeder
python main.py test                # test ölçümleri (sonuclar/ içindekilerin üzerine yazar)
python main.py tahmin goruntu.bmp  # yeni görüntüde tahmin
```

Ağırlıklar depoda olmadığı için `test` ve `tahmin` önce `egit` ister. `NuSeC_MiDeSeC_Colab.ipynb` aynı adımları Colab'da çalıştırır.

## Dosyalar

- `unet_nusec.py`, `yolo_midesec.py`: iki modelin eğitimi, testi ve ölçütleri
- `ortak.py`: veri okuma ve yollar
- `ek_analiz.py`: YOLO hatalarının farklı IoU sınırlarında incelenmesi
- `yolo_gelismis.py`, `YOLO_Gelistirme_Colab.ipynb`: mitoz tespitini iyileştirme denemesi (5 katlı çapraz doğrulama, dört yönde tahmin). Bu denemenin sonucu depoda yok; yukarıdaki sayılar ilk sürüme aittir.
- `sonuclar/`: ölçümler ve eğitim geçmişi

## Sınırlılıklar

- Mitoz eğitim verisi çok az (93 mitoz). Eşik 22 mitozluk doğrulama kümesinde seçildi; duyarlılık orada 0,50 iken testte 0,27'ye düştü.
- Test kümesi küçük (48 mitoz), bu yüzden mitoz sonuçları birkaç tespitle belirgin değişebilir.
- NuSeC'te her hastadan dört görüntü var ve test kümesi hasta başına bir görüntüden oluşuyor. Aynı hastalar eğitimde de bulunduğundan sonuçlar yeni hastalardaki başarıyı göstermez.
- Her model tek bir eğitimle ölçüldü ve başka bir veri setinde denenmedi.
