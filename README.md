# trafikisaret

**Türkiye'ye özgü trafik işareti veri seti ve iki aşamalı tanıma modeli.**
Kendi çektiğim dashcam kayıtlarından etiketlenmiş veri, sıfırdan eğitilmiş
dedektör ve sınıflandırıcı, ve her sayının nereden geldiğinin kaydı.

*A Turkish traffic sign dataset and a two-stage recogniser, labelled and
trained from scratch on my own dashcam footage. English summary below.*

---

## Ne yapıyor

```bash
python scripts/detect_signs.py kare.jpg
python scripts/detect_signs.py video.mkv --start 60 --end 90
```

Aşama 1 **sınıf bağımsız** bir dedektör kareden kutuları çıkarıyor, Aşama 2 her
kırpmayı sınıflandırıyor. Emin olamadığında `?` diyor.

Bölünmenin sebebi veri: 552 kutu 23 etikete dağılınca dedektör için
kullanılamaz hale geliyor (sınıf başına ortalama 24, en incesi 3). Tek sınıfta
toplanınca **hepsi** dedektörü besliyor, sınıf ayrımı da her kutunun başlı
başına bir örnek olduğu kırpma problemine kalıyor.

---

## Veri

Üç dashcam kaydından (Maltepe 75 dk, İstanbul yağmur 19 dk, İstanbul gece
26 dk) 778 kare çıkarıldı, 592'si işlendi.

| | |
|---|---|
| Etiketli kutu | **552** |
| İşlenmiş kare | 592 (133 kutulu, ~145'i negatif örnek) |
| Kullanılan etiket | 23 |
| 15 örnek eşiğini geçen | 10 |
| Sınıflandırıcıda desteklenen | 9 |

Dağılım son derece dengesiz ve bu gizlenmiyor: `yaya_gecidi_uyari` 108 kutu,
`hastane` 3. Eşiğin altında kalan sınıflar `diger`e **doldurulmadı** —
görsel olarak alakasız levhaları tek etikete koymak sınıflandırıcıya çelişki
öğretir. Desteklenmiyorlarsa bu yazılıyor.

`diger` de sınıf sayılmıyor. 38 kutuyla eşiği rahat geçiyor ama içinde 4.90 m
yükseklik tahdidi, mavi mecburi yön dairesi ve iki yönlü yol levhası var; ortak
görsel hiçbir şeyleri yok.

**Görüntüler depoda yok** (plaka ve yüz içeriyor), etiketler var.

---

## Sonuçlar

### Aşama 1 — dedektör

İki modelin de eğitiminde **hiç bulunmayan** 32 kare, 39 kutu:

| model | eğitim | mAP50 | mAP50-95 | kesinlik | duyarlık |
|---|---|---|---|---|---|
| det_640 | 207 kare, 193 kutu, 640 px | 0.622 | 0.278 | 0.743 | 0.666 |
| det_960 | 424 kare, 363 kutu, 960 px | 0.623 | 0.298 | 0.818 | 0.575 |

Veriyi ikiye katlamak ve 960'ta eğitmek ana metriği kıpırdatmadı. Ölçülebilir
kazancın tamamı başka yerden geldi: **640'ta eğitilen modeli 960'ta
çalıştırmak** duyarlığı 0.379'dan 0.724'e çıkardı, hiçbir şey eğitmeden.
1280'de tekrar düşüyor (0.448) — optimum var ve ölçmeden bulunmuyor.

Boru hattı `det_960` kullanıyor: eşit mAP'te daha az yanlış pozitif üretiyor,
demo için doğru takas.

Ayrıntı ve uyarılar: [docs/dedektor-olcumleri.md](docs/dedektor-olcumleri.md).

### Aşama 2 — sınıflandırıcı

9 sınıf, `yolov8n-cls`, 275 eğitim kırpması. Giriş çözünürlüğü ölçüldü:

| giriş | doğruluk (val) | dakika |
|---|---|---|
| 64 | 0.938 | 2.1 |
| 128 | 0.950 | 2.6 |
| **224** | **0.963** | 3.7 |

Kırpmalar ~45×38 piksel; 224'e büyütmek bilgi eklemiyor ama önceden eğitilmiş
omurganın beklediği ölçeğe getiriyor ve ölçülebilir fark yaratıyor.

**Test kümesi** (model seçiminde hiç kullanılmadı), 40 kırpma:

| sınıf | örnek | duyarlık | kesinlik |
|---|---|---|---|
| yaya_gecidi_uyari | 15 | 0.933 | 1.000 |
| viraj | 7 | 1.000 | 1.000 |
| hiz_siniri | 4 | 1.000 | 1.000 |
| kasisli_yol | 4 | 1.000 | 1.000 |
| dur | 3 | 1.000 | 1.000 |
| diger_uyari | 3 | 1.000 | 0.750 |
| yol_ver | 2 | 1.000 | 1.000 |
| duraklama_park_yasak | 1 | 1.000 | 1.000 |
| ileri_mecburi | 1 | 1.000 | 1.000 |
| **GENEL** | **40** | **0.975** | |

Taban çizgisi (hep en kalabalık sınıfı söylemek) 0.375. Tek hata: bir yaya
geçidi levhası `diger_uyari` sanıldı.

**Bu sayı göründüğü kadar güçlü değil ve sebebi önemli.** 40 kırpma yalnızca
**~25 ayrı fiziksel levhadan** geliyor — aynı levhanın farklı mesafelerden
görünümleri tek bir gruba ait ve bölme bunu koruyor, ama ölçümün gerçek
örneklem büyüklüğü kırpma sayısı değil levha sayısı. `duraklama_park_yasak` ve
`ileri_mecburi` sınıflarında test kümesinde **birer levha** var; "duyarlık
1.000" orada "o tek levha tanındı" demek, daha fazlası değil.

Dedektörle karşıtlık asıl hikâye: sınıflandırma bu problemde **kolay** —
kırmızı sekizgen, mavi kare ve sarı üçgen birbirine hiç benzemiyor. Zor olan
kısım levhayı ticari tabela kalabalığında 39×33 pikselden **bulmak**, ve
oradaki mAP 0.62.

---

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

Etiketleme kuyruğu **bilerek ikiye ayrıldı**:

| kuyruk | kare | sonuç |
|---|---|---|
| modelin işaret ettiği | 216 | 150'sinde gerçek levha → 258 kutu |
| modelin görmediğinden rastgele | 100 | 95'i boş, **5'inde levha** |

İkinci kuyruk olmasaydı veri seti "modelin zaten bulabildiği levhalar"a
dönüşürdü. Ölçülen kaçırma oranı: her 20 kareden birinde modelin göremediği
bir levha var.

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
footage — 552 labelled boxes over 592 reviewed frames, three recordings
covering dry daylight, rain and night.

**Two stages.** A class-agnostic detector finds signs; a classifier names them
from the crop. The split is forced by the data: 552 boxes across 23 labels is
useless to a detector, while pooled into one class all 552 feed it, and naming
becomes a crop problem where every box is a whole training sample. The
classifier supports 9 classes and answers `?` below a confidence threshold
rather than guessing among them.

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
are never written as labels without a human keystroke, and a random queue of
frames the model ignored was reviewed alongside the flagged ones — one frame in
twenty held a sign the model could not see, which is exactly the blind spot
that would otherwise have been trained in and then hidden from the metric.
