# Dedektör Ölçümleri, ilk sürüm

> **Bu belge ilk sürümden kaldığı gibi duruyor.** O günkü etiketlerde levhaların dörtte biri eksikti, kutular gevşekti ve
> test karelerindeki bazı levhalar eğitimde de vardı. Buradaki sayılar bugünkülerle karşılaştırılamaz. Çözünürlük, yağmur ve
> gece, kapasite üzerine varılan sonuçlar da o etiketlere dayanıyor. Güncel ölçümler: [olcumler.md](olcumler.md).

Aşama 1 (sınıf bağımsız işaret dedektörü) üzerinde yapılan ölçümlerin kaydı.
Buradaki amaç sonucu güzel göstermek değil, **hangi müdahalenin ne kazandırdığını
ayırmak** — çünkü ikisi bu projede aynı şey çıkmadı.

---

## 1. Çözünürlük: kazanç çıkarımda, eğitimde değil

İlk model 640 pikselde eğitildi. Aynı ağırlıkla, aynı test kümesinde, yalnızca
**çıkarım** çözünürlüğü değiştirilerek ölçüldü (17 kare, 29 kutu, eşik 0.05):

| çıkarım | bulunan | duyarlık |
|---|---|---|
| 640 (eğitim çözünürlüğü) | 11 / 29 | 0.379 |
| **960** | **21 / 29** | **0.724** |
| 1280 | 13 / 29 | 0.448 |

Kutu medyanı 39×33 piksel. 1920 genişlikteki kare 640'a ölçeklenince levha ağın
girdisinde ~13 piksele iniyor ve dedektörün çözebileceği sınırın altına giriyor;
960'ta ~20 piksel kalıyor.

**1280'in daha kötü çıkması bu bulguyu ölçüm yapan şey.** "Büyük her zaman daha
iyi" olsaydı 1280 en iyisi olurdu. Eğitim çözünürlüğünden fazla uzaklaşınca
özellikler artık öğrenilene benzemiyor. Optimum var ve ölçmeden bulunmuyor.

---

## 2. Sızıntı: sayı şişmedi, anlamsızlaştı

Veri seti ikiye katlanınca yeniden bölündü. `split_dataset.py` çıktı
klasörlerine yazıyordu ama **önce silmiyordu**; önceki bölmede doğrulamada olan
bir kare yenisinde eğitime geçince eski kopyası yerinde kaldı.

```
bölme betiğinin dediği : train 424 / val 103 / test  65
klasörlerde gerçekte   : train 470 / val 155 / test  81
train ∩ val  : 66 kare
train ∩ test : 34 kare
```

O bölmeyle eğitilen koşu mAP50 **0.694** bildirdi. Temiz bölmeyle yeniden
eğitilince **0.726** çıktı — yani **daha yüksek**.

Bu, sezginin tersi ve dersi tam da bu: kirlenme sayıyı mutlaka şişirmez,
**anlamsız kılar**. İki koşu farklı doğrulama kümelerinde ölçüldüğü için (173
kutuya karşı 115) karşılaştırma zaten hiçbir yönde geçerli değildi. "Sızıntı
varsa sonuç iyimserdir" diye düşünüp kirli sayıyı üst sınır saymak da hata
olurdu.

Kusur `tests/test_split.py` ile teste bağlandı. Kirli koşu `runs/det_960_KIRLI`
altında duruyor; silmek yerine dürüst olanın yanında bırakıldı.

---

## 3. 640 ile 960 eğitimi: ana metrikte fark yok

İki modeli karşılaştırmanın tek dürüst yolu, **ikisinin de eğitiminde hiç
bulunmayan** karelerde ölçmek. `det_640` ilk turun karelerinde eğitildi, yani
mevcut test kümesinin %51'ini görmüş olabilir. Kalan 32 kare (39 kutu) ikisi
için de temiz:

| model | eğitim | mAP50 | mAP50-95 | kesinlik | duyarlık |
|---|---|---|---|---|---|
| det_640 | 207 kare, 193 kutu, 640 px | 0.622 | 0.278 | 0.743 | 0.666 |
| det_960 | 424 kare, 363 kutu, 960 px | 0.623 | 0.298 | 0.818 | 0.575 |

**mAP50 aynı: 0.622'ye karşı 0.623.** Veriyi ikiye katlamak ve çözünürlüğü
yükseltmek — 3.3 saat CPU — ana metriği kıpırdatmadı. Değişen şey dengenin
yeri: 960 daha az yanlış pozitif üretiyor (kesinlik 0.74 → 0.82), karşılığında
daha az levha buluyor (duyarlık 0.67 → 0.58).

Aynı karelerde `det_640`'ın **görmüş olabileceği** eski karelere bakınca fark
çarpıcı: duyarlık 0.714'e karşı 0.343. Bu, `det_640`'ın üstünlüğü değil
**ezberi**. Kirli karşılaştırma yapılsaydı yanlış model seçilirdi.

### Ne anlama geliyor

Ölçülebilir kazancın tamamı **çıkarımı 960'ta çalıştırmaktan** geldi. Eğitimi
960'a taşımak ve veriyi ikiye katlamak ek bir şey vermedi. Muhtemel sebep,
darboğazın artık çözünürlük ya da veri miktarı değil **model kapasitesi**
olması — yolov8n 3 milyon parametreli en küçük model.

### Uyarı

39 kutu. Bu büyüklükte 0.622 ile 0.623 arasındaki fark da, 27 ile 26 bulunan
kutu arasındaki fark da gürültü. Tablodan çıkarılabilecek tek sağlam sonuç
"belirgin bir kazanç yok" — "960 kesinlikle daha iyi/kötü" değil.

---

## 3b. Darboğaz kapasite değil veri — kayıp eğrilerinden okundu

Bölüm 3 "muhtemel sebep model kapasitesi" diye bitiyordu. Bu bir hipotezdi ve
ucuza sınandı: daha büyük model denemek yerine `results.csv`'deki eğitim ve
doğrulama kayıplarına bakmak yetti.

`det_960`, kutu kaybı:

| epoch | eğitim | doğrulama | fark |
|---|---|---|---|
| 7 | 2.241 | 2.249 | 0.01 |
| 19 | 1.947 | 2.082 | 0.14 |
| 31 | 1.650 | 2.040 | 0.39 |
| 40 | 1.567 | 2.066 | **0.50** |

Doğrulama kaybı 13. epoch'tan sonra düzleşiyor, eğitim kaybı düşmeye devam
ediyor ve aradaki fark açılıyor. Bu **ezberleme** deseni: model eğitim
kümesinde iyileşiyor, doğrulamada iyileşmiyor.

`det_640`'ta aynı şey daha keskin: doğrulama kutu kaybı 3.305'ten yalnızca
3.104'e inerken eğitim 2.684'ten 1.588'e düşüyor, ve mAP50 41. epoch'ta
0.251'e çıkıp 60. epoch'ta 0.194'e geriliyor.

**Sonuç: kapasite darboğaz değil.** Daha büyük bir model (yolov8s, ~3.7x
parametre) 363 kutuluk bir kümede daha hızlı ezberler; sorunu çözmez,
hızlandırır. CPU'da 5-13 saat sürecek o deney yapılmadı ve yapılmamasının
gerekçesi bu tablo.

Doğru müdahale daha fazla etiketli veri. Nereden geleceği de ölçüldü:

| kaynak | süre | kare | kutu | örnekleme |
|---|---|---|---|---|
| maltepe | 76 dk | 462 | 452 | 9.8 sn |
| istabul_yagmur | 19 dk | 74 | 66 | 15.4 sn |
| istanbul_gece | 26 dk | 56 | 34 | 27.9 sn |

Yağmur ve gece 1.6x ve 2.8x daha seyrek örneklenmiş ve 552 kutunun ancak
100'ünü veriyor. Model de tam orada zayıf: bölüm 3'teki tabloda `det_960`
yeni maltepe karelerinde 0.667 duyarlık alırken eski karelerde (yağmur ve
gece dahil) 0.343 alıyor. Veri en ince olduğu yerde model en kötü.

---

## 3c. Ölçüt zorlaşınca sayı düşer — model gerilemeden

Yağmur ve gece verisi eklendikten sonra dedektör yeniden eğitildi (495 kutu,
öncekinde 363). Kendi test kümesinde **mAP50 0.515**. Bir önceki tur 0.62
demişti. Bu bir gerileme gibi görünüyor ve değil.

Sebep test kümesinin kendisinin değişmesi: artık kutuların **%35'i yağmur ve
gece**, önceki turda neredeyse tamamı gündüz maltepe'ydi. Aynı modeli kesitlere
ayırınca görünüyor:

| kesit | kare | kutu | mAP50 | mAP50-95 | kesinlik | duyarlık |
|---|---|---|---|---|---|---|
| gündüz (maltepe) | 45 | 49 | **0.608** | 0.256 | 0.691 | 0.592 |
| yağmur + gece | 47 | 26 | **0.361** | 0.239 | 0.564 | 0.385 |
| toplam | 92 | 75 | 0.515 | 0.238 | 0.677 | 0.532 |

Gündüzde 0.608 — önceki turun gündüz ölçümü olan 0.623 ile aynı sayılır.
Model orada ne kazandı ne kaybetti. Düşüşün tamamı, kümeye kendisinden çok
daha zor bir kesit girmesinden geliyor.

Bunu görmeden bakan biri "veri iki katına çıktı, model kötüleşti" derdi.
Doğrusu şu: **ölçüt dürüstleşti.** Önceki 0.62, modelin kolay koşullardaki
halini bütün performansı sanmaktı. Yağmur ve gece verisi eklenmeden önce o
zayıflık ölçülemiyordu bile.

Ve zayıflık duruyor: 195 yağmur/gece kutusuyla eğitilmiş olmasına ragmen o
kesitte 0.361. Veri yardım etti ama açığı kapatmadı.

### Üç modelin karşılaştırması, ve neden zor

`det_640`, `det_960 v1` ve `det_960 v2` farklı bölmelerde eğitildi, yani
karşılaştırma ancak **üçünün de eğitiminde bulunmayan** karelerde geçerli.
O kesit git geçmişinden bulunuyor: son etiketleme turunda eklenen etiketler,
tanımı gereği eski modellere görünmemişti.

| model | eğitim | kare | kutu | mAP50 | kesinlik | duyarlık |
|---|---|---|---|---|---|---|
| det_640 | 193 kutu, 640 px | 31 | 21 | 0.345 | 0.446 | 0.333 |
| det_960 v1 | 363 kutu, 960 px | 31 | 21 | 0.411 | 0.893 | 0.333 |
| det_960 v2 | 495 kutu, 960 px | 31 | 21 | 0.396 | 0.540 | **0.429** |

Daha geniş kesitte (doğrulama da dahil, 63 kare / 50 kutu — ama `val` v2'nin
checkpoint seçiminde kullanıldığı için onu hafifçe kayırır):

| model | mAP50 | kesinlik | duyarlık |
|---|---|---|---|
| det_640 | 0.443 | 0.531 | 0.431 |
| det_960 v1 | 0.450 | 0.851 | 0.420 |
| det_960 v2 | **0.509** | 0.666 | **0.480** |

v2 iki kesitte de en yüksek duyarlığı veriyor ve geniş kesitte mAP50'de de
önde. Yön doğru: daha fazla veri, daha çok levha buluyor.

**Ama bu tablo bir iddiayı taşıyamaz.** 21 ve 50 kutuda 0.396 ile 0.411
arasındaki fark birkaç kutu demek. Söylenebilecek tek şey "yön olumlu";
"v2 daha iyidir" değil.

Bu, projenin **kendi test kümesinin çözünürlük sınırına** dayandığı üçüncü
ölçüm. Bundan sonraki her model karşılaştırması, karşılaştırmanın kendisi için
ayrılmış daha büyük bir kümeye ihtiyaç duyacak.

---

## 4. Ön-işaretleme eşiği

Öneri üretirken hataların maliyeti simetrik değil: kaçırılan levhayı insan
sıfırdan çizer, fazla kutuyu bir tuşla siler. Bu yüzden eşik düşük tutuluyor.

Bastırma (NMS) eşiği 0.7'den 0.45'e çekildi — aynı levhanın üstüne üç kutu
düşmesini engelliyor:

| NMS | duyarlık | fazla kutu/kare |
|---|---|---|
| 0.70 | 0.655 | 0.47 |
| 0.45 | 0.655 | 0.35 |
| 0.30 | 0.655 | 0.35 |

Duyarlık değişmiyor, gereksiz kutu üçte bir azalıyor.

### Önerilerin kalitesi: nerede ölçüldüğü belirleyici

İlk gözden geçirme turunda 43 önerinin ancak 10'u gerçek levhaydı ve bu
"model çöp üretiyor" gibi göründü. Ama o tur **zaten "işaret yok" diye
işaretlenmiş** karelerde yapılmıştı; orada modelin her isabeti tanım gereği
hata adayıydı. Taze görüntüde ölçülünce: modelin işaret ettiği 216 karenin
150'sinde gerçek levha vardı.

Aynı model, aynı eşik, iki farklı sayı. Fark modelde değil, kesitte.

---

## 5. Modelin gerçekten öğrendiği şey

Yanlış pozitiflere bakmak, metrikten daha çok şey anlatıyor. Model şunlara kutu
attı: Redbull logosu, Shell tabelası, kırmızı "MO" ve "940" yazıları,
McDonald's M'i, bir aracın stop lambası, servis aracındaki "OKUL TAŞITI"
yazısı, altın rengi lokanta tabelası.

Yani öğrendiği şey henüz "trafik işareti" değil, **"kırmızı kontrastlı
dikdörtgen"**. Bu, projenin ilk haftasında renk/şekil sezgiselini çökerten
hatanın aynısı (200 karenin 196'sı işaretlenmişti).

Bunun negatif örnek azlığı olmadığı ölçüldü: modelin yanlışlıkla ateşlediği 31
karenin **23'ü zaten eğitim kümesinde negatif örnekti**. Model onlara bakmış,
"burada levha yok" denmiş, yine de ateşliyor. Daha fazla negatif eklemek bu
sorunu çözmez.

---

## 6. Modelin göremediği levhalar

Modelin hiç kutu önermediği karelerden rastgele 100 tanesi elle gözden
geçirildi: **95'i gerçekten boştu, 5'inde levha vardı** (6 kutu).

İki yönü de önemli:

- Kare düzeyinde eleme sağlam. Önerisiz kareleri atlamak pervasızlık değil.
- Ama her 20 kareden birinde modelin göremediği bir levha var. Yalnızca
  önerili kareler etiketlenseydi veri seti "modelin zaten bulabildiği
  levhalar"a dönüşür, körlük bir sonraki eğitime yazılır ve **ölçüm bunu
  göstermezdi** — aynı körlük hem tahminde hem "gerçek"te bulunacağı için.

Bu yüzden etiketleme kuyruğu ikiye ayrıldı ve rastgele örneklem korundu.
