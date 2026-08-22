# trafikisaret

**Türkiye'ye özgü trafik işareti veri seti ve iki aşamalı tanıma modeli.**
Kendi çektiğim dashcam kayıtlarından etiketlenmiş veri, sıfırdan eğitilmiş
dedektör ve sınıflandırıcı, ve her sayının nereden geldiğinin kaydı.

*A Turkish traffic sign dataset and a two-stage recogniser, labelled and
trained from scratch on my own dashcam footage. English summary below.*

![Üç koşulda boru hattı](docs/demo.jpg)

*Gündüz, yağmur ve gece — aynı model. Araçlar ve yayalar `scripts/make_demo.py`
tarafından otomatik bulanıklaştırıldı; tespit **orijinal** karede yapıldı,
bulanıklık yalnızca çizim katmanına uygulandı. Gece karesinde tek işaret
görünüyor ve bu bilinçli: model orada zayıf ve demo bunu gizlemiyor.*

---

## Ne yapıyor

```bash
python scripts/detect_signs.py kare.jpg
python scripts/detect_signs.py video.mkv --start 60 --end 90
```

Aşama 1 **sınıf bağımsız** bir dedektör kareden kutuları çıkarıyor, Aşama 2 her
kırpmayı sınıflandırıyor. Emin olamadığında `?` diyor.

Bölünmenin sebebi veri: 717 kutu 23 etikete dağılınca dedektör için
kullanılamaz hale geliyor (sınıf başına ortalama 31, en incesi 3). Tek sınıfta
toplanınca **hepsi** dedektörü besliyor, sınıf ayrımı da her kutunun başlı
başına bir örnek olduğu kırpma problemine kalıyor.

---

## Veri

Üç dashcam kaydından (Maltepe 75 dk, İstanbul yağmur 19 dk, İstanbul gece
26 dk) 1179 kare çıkarıldı, 787'si işlendi.

| | |
|---|---|
| Etiketli kutu | **717** |
| İşlenmiş kare | 787 |
| Kaynak dağılımı | maltepe 452, yağmur 163, gece 102 |
| Kullanılan etiket | 23 |
| 15 örnek eşiğini geçen | 15 |
| Sınıflandırıcıda desteklenen | 14 |

Dağılım son derece dengesiz ve bu gizlenmiyor: `yaya_gecidi_uyari` 134 kutu,
`hastane` 3. Eşiğin altında kalan sınıflar `diger`e **doldurulmadı** —
görsel olarak alakasız levhaları tek etikete koymak sınıflandırıcıya çelişki
öğretir. Desteklenmiyorlarsa bu yazılıyor.

`diger` de sınıf sayılmıyor. Eşiği rahat geçiyor ama içinde 4.90 m yükseklik
tahdidi, mavi mecburi yön dairesi ve iki yönlü yol levhası var; ortak görsel
hiçbir şeyleri yok — büyüdükçe daha da karışık hale gelen bir klasör.

**Görüntüler depoda yok** (plaka ve yüz içeriyor), etiketler var.

---

## Sonuçlar

### Aşama 1 — dedektör

`yolov8n`, 960 px, 495 eğitim kutusu. Ayrılmış test kümesinde (92 kare, 75
kutu) **mAP50 0.515**. Ama bu tek sayı iki farklı gerçeği gizliyor:

| kesit | kare | kutu | mAP50 | duyarlık |
|---|---|---|---|---|
| gündüz | 45 | 49 | **0.608** | 0.592 |
| yağmur + gece | 47 | 26 | **0.361** | 0.385 |
| toplam | 92 | 75 | 0.515 | 0.532 |

**Bir önceki tur 0.62 demişti ve bu bir gerileme değil.** Test kümesinin
kendisi zorlaştı: kutuların %35'i artık yağmur ve gece, önceki turda neredeyse
tamamı gündüzdü. Aynı koşulda model aynı yerde duruyor (0.608'e karşı 0.623).
Düşüşün tamamı ölçütün dürüstleşmesinden geliyor — önceki 0.62, modelin kolay
koşullardaki halini bütün performansı sanmaktı, ve o zayıflık yağmur/gece
verisi eklenmeden **ölçülebilir bile değildi**.

Çözünürlük bulgusu, kazancın nereden geldiğini ayırıyor: 640'ta eğitilen modeli
960'ta **çalıştırmak** duyarlığı 0.379'dan 0.724'e çıkardı, hiçbir şey
eğitmeden. 1280'de tekrar düşüyor (0.448) — optimum var ve ölçmeden bulunmuyor.
Eğitimi 960'a taşımak buna ek bir şey vermedi.

Darboğaz kapasite değil: kayıp eğrilerinde eğitim kaybı düşerken doğrulama
düzleşiyor ve fark 0.01'den 0.50'ye açılıyor — ezberleme deseni. Daha büyük bir
model bunu hızlandırırdı, düzeltmezdi. O yüzden `yolov8s` denenmedi.

Modeller arası karşılaştırma, üçünün de eğitiminde bulunmayan karelerde
yapılabiliyor ve orada yalnızca 21-50 kutu kalıyor: yön olumlu (v2 her iki
kesitte de en yüksek duyarlığı veriyor) ama bu büyüklük bir iddiayı taşımıyor.
Proje **kendi test kümesinin çözünürlük sınırına** dayandı.

Ayrıntı, tablolar ve uyarılar:
[docs/dedektor-olcumleri.md](docs/dedektor-olcumleri.md).

### Aşama 2 — sınıflandırıcı

14 sınıf, `yolov8n-cls`, 404 eğitim kırpması. Giriş çözünürlüğü yine ölçüldü ve
sonuç bir önceki turdan **farklı** çıktı:

| giriş | doğruluk (val) | sınıf ortalaması | dakika |
|---|---|---|---|
| **128** | 0.932 | **0.898** | 4.5 |
| 224 | 0.932 | 0.872 | 7.3 |

9 sınıflı turda 224 kazanıyordu (0.963'e karşı 0.950). Sınıf sayısı ve veri
artınca üstünlük kayboldu, hatta sınıf ortalamasında 128 öne geçti. Aynı
ayarın iki turda iki farklı cevabı olması, bir kez ölçüp sabitlemenin neden
yetmediğini gösteriyor.

**Test kümesi** (model seçiminde hiç kullanılmadı), 64 kırpma, taban 0.250:

| sınıf | örnek | duyarlık | kesinlik |
|---|---|---|---|
| yaya_gecidi_uyari | 16 | 1.000 | 1.000 |
| dur | 9 | 1.000 | 1.000 |
| yol_ver | 5 | 1.000 | 1.000 |
| duraklama_park_yasak | 5 | 1.000 | 1.000 |
| diger_uyari | 5 | 1.000 | 1.000 |
| ileri_mecburi | 5 | **0.600** | 1.000 |
| girisi_olmayan_yol | 4 | 1.000 | 1.000 |
| hiz_siniri | 4 | 1.000 | 0.800 |
| u_donusu_yasak | 3 | **0.667** | 1.000 |
| viraj | 3 | 1.000 | 1.000 |
| sola_donulmez | 2 | 1.000 | 1.000 |
| saga_donulmez | 1 | 1.000 | 1.000 |
| kasisli_yol | 1 | 1.000 | 1.000 |
| yonlendirme | 1 | 1.000 | **0.333** |
| **GENEL** | **64** | **0.953** | |

Sınıf ortalaması 0.948. Üç hata var ve üçü de aynı şeyi söylüyor:

```
1x  u_donusu_yasak  ->  hiz_siniri      (ikisi de kırmızı daire)
2x  ileri_mecburi   ->  yonlendirme     (ikisi de mavi)
```

Karışmalar **renk ailesi içinde** kalıyor. Model şekli ve rengi öğrenmiş,
küçük boyutta piktogram detayında zorlanıyor. `yonlendirme`'nin 0.333 kesinliği
de bunun aynası: üç kez tahmin edilmiş, ikisi aslında `ileri_mecburi`ymiş.

Paydası bu tur belirgin düzeldi: 64 kırpma **52 ayrı fiziksel levhadan**
geliyor (önceki turda 40 kırpma / 25 levha). Yine de `saga_donulmez`,
`kasisli_yol` ve `yonlendirme` sınıflarında test kümesinde birer levha var;
oradaki 1.000 "o tek levha tanındı" demek.

Dedektörle karşıtlık asıl hikâye: sınıflandırma bu problemde **kolay** —
kırmızı sekizgen, mavi kare ve sarı üçgen birbirine hiç benzemiyor. Zor olan
kısım levhayı ticari tabela kalabalığında 39×33 pikselden **bulmak**.

## Ölçüm disiplini

Bu projede asıl iş modeli eğitmek değil, **sayıların yalan söylememesini
sağlamak** oldu. Bulunan ve düzeltilen dört sessiz hata:

**Bölme sızıntısı.** `split_dataset.py` çıktı klasörlerini temizlemeden
yazıyordu. Veri seti büyüyüp yeniden bölününce bir kare hem eğitimde hem
doğrulamada bulundu — 66 kare. O bölmeyle eğitilen koşu 0.694 bildirdi, temiz
koşu 0.726. **Kirlenme sayıyı şişirmedi, anlamsız kıldı**; iki koşu farklı
kümelerde ölçülmüştü. `tests/test_split.py` bunu yakalıyor (düzeltme geri
alınınca gerçekten patlıyor — kontrol edildi).

**Görülmüş kareyle karşılaştırma.** `det_640`, test kümesinin %51'ini eğitimde
görmüş olabilir. O karelerde 0.714 duyarlık veriyor, `det_960` 0.343. Kirli
karşılaştırmaya bakılsaydı yanlış model seçilirdi; 0.714 üstünlük değil ezber.

**Karar verilmemiş kare negatif sayılıyordu.** Etiketleme aracı her kare
geçişinde kaydediyordu ve kutu yoksa boş dosya yazıyordu — yani `n` ile hızlıca
geçilen kare "incelendi, işaret yok" olarak eğitime giriyordu. Somut kurbanı
bulundu: `istanbul_gece_00170` boş işaretlenmiş ama içinde yaya geçidi levhası
var, üstelik aynı levha komşu üç karede etiketli.

**Değerlendirmede sessizce doğru sayma.** Sınıflandırıcı raporunda tanınmayan
bir sınıf adı `index.get(ad, gercek)` ile **doğru tahmin** olarak sayılıyordu.
Hiçbir şey yanlış görünmez, doğruluk sadece yüksek çıkardı.

---

## Model destekli etiketleme

İkinci tur için dedektör kutu **önerisi** üretti. Öneriler `data/frames`'e
asla yazılmıyor, ayrı klasöre gidiyor ve insan onayından geçmeden etiket
olmuyor. Model kendi tahminiyle eğitilirse öğrendiği şey veri değil kendi
önyargısı olur — ve mAP bunu göstermez, çünkü aynı körlük hem tahminde hem
"gerçek"te bulunur.

Etiketleme kuyruğu **bilerek ikiye ayrıldı** — her partide, modelin işaret
ettikleri ve modelin sessizce geçtiklerinden rastgele bir örneklem:

| parti | kuyruk | kare | kutulu | kutu |
|---|---|---|---|---|
| gündüz | önerili | 216 | 150 | 258 |
| gündüz | **rastgele** | 100 | **5** | 6 |
| yağmur + gece | önerili | 96 | 67 | 130 |
| yağmur + gece | **rastgele** | 100 | **21** | 35 |

Rastgele kuyruk sıkıcı, ve iki turda da en çok şeyi o öğretti. **Kaçırma oranı
koşula göre dört kattan fazla değişiyor**: gündüzde 100 karenin 5'inde modelin
göremediği bir levha varken, yağmur ve gecede 21'inde var. O 35 kutu hiçbir
model destekli yoldan ulaşılamazdı — tanımı gereği modele görünmezler. Sadece
önerili kuyruk etiketlenseydi hepsi kaybolur, bir sonraki model aynı levhaları
görmemeye devam eder, **ve ölçüm buna itiraz etmezdi**: aynı körlük hem
tahminde hem "gerçek"te bulunacağı için doğrulama kümesi de onları içermezdi.

**Modelin gerçekten öğrendiği şey** yanlış pozitiflerden okunuyor: Redbull
logosu, Shell tabelası, araç stop lambası, servis aracındaki "OKUL TAŞITI"
yazısı. Henüz "trafik işareti" değil, "kırmızı kontrastlı dikdörtgen". Bunun
negatif örnek azlığı olmadığı ölçüldü — yanlış ateşlediği 31 karenin 23'ü
zaten eğitim kümesinde negatifti.

---

## Kurulum ve akış

```bash
python -m venv .venv && .venv\Scripts\activate
pip install ultralytics opencv-python

python scripts/extract_frames.py <video> --count 500 --start 2450
python scripts/label.py --new --suggest data/suggestions
python scripts/split_dataset.py --agnostic --out data/dataset_agnostic
python scripts/train_detector.py --imgsz 960
python scripts/split_crops.py
python scripts/train_classifier.py
python scripts/detect_signs.py <kare veya video>
```

`scripts/training_status.py` eğitim sürerken durumu okur.
Testler: `tests/test_keys.py`, `test_save.py`, `test_suggest.py`, `test_split.py`.

Etiketleme kuralları: [docs/etiketleme-kilavuzu.md](docs/etiketleme-kilavuzu.md).
Kapsam ve gerekçeler: [docs/on-rapor.md](docs/on-rapor.md).

---

## Kapsam dışı — bilinçli

- **Gerçek zamanlı çalışma.** CPU'da kare başına saniyeler sürüyor.
- **Veri setinin yayımlanması.** Görüntülerde plaka ve yüz var.
- İlk projeyle (otonomarac) entegrasyon.
- 15 örneğin altındaki 14 sınıf.

---

## English

A Turkish traffic sign dataset and recogniser built from my own dashcam
footage — 717 labelled boxes over 787 reviewed frames, three recordings
covering dry daylight, rain and night.

**Two stages.** A class-agnostic detector finds signs; a classifier names them
from the crop. The split is forced by the data: 717 boxes across 23 labels is
useless to a detector, while pooled into one class all 717 feed it, and naming
becomes a crop problem where every box is a whole training sample. The
classifier supports 14 classes at 0.953 on held-out crops, and answers `?`
below a confidence threshold rather than guessing among them.

**The detector result is a negative one, honestly reported.** On 32 frames
neither model ever trained on, training at 960 px with twice the data scored
mAP50 0.623 against the older 640 px model's 0.622. The entire measurable gain
came from *running* the old model at 960 instead of 640, which lifted recall
from 0.379 to 0.724 without training anything — and 1280 is worse again, so
there is an optimum rather than a direction.

**Most of the work went into stopping the numbers from lying.** A split script
that wrote without clearing its output put 66 frames in both train and
validation; the contaminated run reported 0.694 and the clean rerun 0.726, so
contamination voided the number rather than inflating it. The older detector
looked far better than the new one on frames it had memorised. The labelling
tool recorded merely-scrolled-past frames as confirmed sign-free, and a real
missed sign was found that way. The classifier's own report counted an
unrecognised class name as a correct prediction. Each is fixed, and the ones
that could recur silently are under test.

**Labelling was model-assisted but deliberately not model-shaped.** Suggestions
are never written as labels without a human keystroke, and every batch pairs the
flagged frames with a random sample of the ones the model passed over in
silence. That second queue is tedious and it taught the most: in daylight 5 of
100 silent frames held a sign, on wet and dark footage 21 of 100 did. The miss
rate is four times worse exactly where the model is weakest, and those boxes are
unreachable by any model-assisted route — invisible to the detector by
definition. Labelling only the flagged frames would have trained the next model
to keep ignoring rain and night, and the metric would have agreed with it,
because a validation set drawn from the same pass would be blind in the same
place.
