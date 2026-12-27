# trafikisaret

**Türkiye yollarından bir trafik levhası veri seti ve onunla eğitilmiş iki aşamalı tanıyıcı.** 788 kare, 1018 levha, üç
koşul: gündüz, yağmur, gece. Her kareyi, içindeki levhaların hiçbirini görmemiş modeller ölçtü.

*A Turkish traffic sign dataset and a two-stage recogniser. [English summary below](#english).*

![Gündüz, yağmur ve gece karesinde bulunan ve adlandırılan levhalar](docs/demo.jpg)

*Cevaplar, bu kareleri eğitimde hiç görmemiş modellerin. Yağmur karesindeki viraj levhasının adı yanlış. Araçları ve
insanları `scripts/make_demo.py` sonradan bulanıklaştırıyor.*

## Sonuç

<!-- tablo:sonuc -->
|  | kare | levha | AP50 | bulunan levha | levha çıkan kutu |
| --- | ---: | ---: | ---: | ---: | ---: |
| gündüz | 462 | 640 | 0.943 | %87 | %95 |
| yağmur | 182 | 242 | 0.874 | %76 | %87 |
| gece | 144 | 136 | 0.864 | %80 | %83 |
| **hepsi** | 788 | 1018 | **0.916** (0.891 ile 0.940) | %84 | %91 |
<!-- /tablo -->

Parantezdeki %95 aralığı. AP50, gerçek levhayla en az yarı yarıya örtüşen kutuyu doğru sayan puan, 1 en iyisi. Son iki
sütun tek bir güven eşiğinde ve o eşik ölçülen karelerden seçilmedi.

Cevap iki modelden geliyor. Dedektör karede levhaya benzeyen yerleri buluyor. İkinci model her birine yakından bakıyor:
ya levhanın adını söylüyor, ya listesinde yoksa ya da seçemiyorsa `?` diyor, ya da levha değilse eliyor. Bildiği 28
sınıfın 930 levhasında adların doğruluğu **0.909** (0.876 ile 0.937). Kareden başlayıp doğru ada varan levha oranı %81.

Boya, sınıfa ve tura göre ayrıntı: [docs/olcumler.md](docs/olcumler.md).

## İlk sürüm neden yanılıyordu

İlk sürüm kendi test kümesinde 0.515 ölçmüş, modelin yağmurda ve gecede zayıf kaldığı sonucuna varmıştı. Bu sürüm işe
modeli büyüterek değil etiketlere bakarak başladı. Üç sorun üst üste binmiş:

- **Levhaların üçte biri etiketsizdi.** Bugün puanlanan 1018 levhanın 334 tanesi ilk sürümde yoktu. Böyle bir levhayı
  bulan model yanlış yapmış sayılıyordu. Eğitimde de aynı yere "burada levha yok" deniyordu.
- **Kutular gevşekti.** Aynı levhanın iki karede ayrı ayrı çizilmiş kutuları birbirinin üstüne taşınınca ortanca örtüşme
  0.62, çiftlerin dörtte biri 0.50'nin altında. AP50 tam 0.50'den kesiyor. Kenara oturtulan kutularda aynı ölçü 0.95.
- **Adlar karışıktı.** 717 kutunun 291 tanesinde doğru ad o günkü listede hiç yoktu, 38 tanesinde yanlıştı.

Bu etiketlerle kusursuz bir model bile zayıf görünürdü. Bugünkü levhalar onun cevabı sayılıp ilk sürümün etiketleriyle
puanlanınca eski kutuların %73'ü bulunmuş, verdiği cevapların %52'si yanlış çıkmış oluyor.

Düzeltilmiş etiketlerle, ilk sürümün kendi test kareleri:

<!-- tablo:ayni_kareler -->
| AP50, 92 kare, 103 levha | ilk sürüm | bu sürüm, yalnız dedektör | bu sürüm |
| --- | ---: | ---: | ---: |
| gündüz | 0.423 | 0.950 | 0.993 |
| yağmur ve gece | 0.317 | 0.575 | 0.877 |
| **hepsi** | 0.389 | 0.804 | 0.968 |
<!-- /tablo -->

Bu tablo iki sürümü aynı karelerde yan yana koymak için. Yeni sürüm o 92 karede kendi ortalamasının üstünde çıkıyor,
düzeyini söyleyen sayı yukarıdaki 0.916.

| İlk sürüm ne diyordu | Bugün bilinen |
|---|---|
| Dedektör 0.515 | Aynı model, aynı kareler, düzeltilmiş etiketler: 0.389 |
| Yağmurda ve gecede zayıf (0.608'e karşı 0.361) | Aynı modelin farkı 0.423'e karşı 0.317. Gerisi etiketlerden geliyormuş |
| 960 piksel en iyi çözünürlük, 1280'de duyarlık düşüyor | 29 kutuda ölçülmüştü. Yeni model kareyi küçültmeden gördüğü için böyle bir ayar kalmadı |
| Sınıflandırıcı 0.953 | 64 kırpmada. Şimdi 930 kırpmada 0.909, üstelik daha çok sınıfla |

İki model arasındaki fark yalnızca etiketlerden gelmiyor. Yeni dedektör Open Images'ta levha görmüş bir ağdan başlıyor,
kareyi küçültmeden görüyor ve aynı levhanın videodaki komşu karelerinden de öğreniyor. Bunların tek tek ne kazandırdığı
ölçülmedi. Ölçülen tek parça ikinci modelin elemesi, [aşağıda](#levha-olmayanı-da-öğrendi).

## Etiketler nasıl düzeltildi

Modellerin ya da video takibinin işaret ettiği ama etikette olmayan her yere tek tek bakıldı:

<!-- tablo:denetim -->
| denetim turu | bakılan yer | yeni levha | puanlanmayan | aynı levhanın ikinci kutusu | levha değil |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1690 | 247 | 299 | 65 | 1079 |
| 2 | 49 | 12 | 34 | 3 | 0 |
| 3 | 2755 | 53 | 124 | 6 | 2572 |
| 4 | 35 | 3 | 23 | 8 | 1 |
| 5 | 597 | 11 | 19 | 7 | 560 |
| 6 | 394 | 19 | 8 | 58 | 309 |
<!-- /tablo -->

Unutulan levhaların çoğunu modeller gösterdi, sonra modeller o levhalarla da ölçüldü. Bu döngü puanı şişirmiyor. İlk
sürümde elle işaretlenmiş 684 levhanın %90'ı bulunuyor, sonradan bir modelin gösterdiği 306 levhanın %73'ü. Unutulanlar
küçük levhalar: kısa kenarları ortanca 16 piksel, elle işaretlenenlerinki 26. Modellerin gösterdikleri hiç
puanlanmasaydı AP50 0.930 olurdu.

"Levha değil" denenler dahil bütün kararlar [`data/audit.csv`](data/audit.csv) içinde, ilk sürümün kutuları
[`data/v1_labels.csv`](data/v1_labels.csv) içinde duruyor. Her kutunun nereden geldiği
[`data/sources.csv`](data/sources.csv) dosyasında yazıyor.

Aynı fiziksel levha birkaç karede görünebiliyor. Hangi kutuların aynı levha olduğu video takibinden ve sahne
geometrisinden çıkarıldı: 1096 kutu, 914 ayrı levha.

## Levha olmayanı da öğrendi

Denetimde 4521 yere "levha değil" denmişti: dükkân tabelaları, stop lambaları, levhaların arka yüzleri. Bunları bir
dedektör, düşük güvenle de olsa, levha sanmıştı. İkinci model onlardan yeni bir cevap öğrendi: *burada levha yok*.
Kutunun son puanı artık dedektörün güveni ile ikinci modelin orada levha görme olasılığının çarpımı.

<!-- tablo:eleme -->
| yalnız dedektör → elemeyle | AP50 | bulunan levha | levha çıkan kutu | karede yanlış kutu |
| --- | ---: | ---: | ---: | ---: |
| gündüz | 0.882 → 0.943 | %79 → %87 | %90 → %95 | 0.12 → 0.07 |
| yağmur | 0.709 → 0.874 | %64 → %76 | %69 → %87 | 0.38 → 0.15 |
| gece | 0.733 → 0.864 | %72 → %80 | %62 → %83 | 0.42 → 0.16 |
| **hepsi** | 0.813 → 0.916 | %74 → %84 | %80 → %91 | 0.24 → 0.10 |
<!-- /tablo -->

AP50'deki kazanç 0.103, %95 aralığı 0.079 ile 0.136. Burada da kural aynı: bir katı ölçen model, o katın karelerinde
verilmiş "levha değil" kararlarını görmedi.

## Nasıl ölçülüyor

1. **Beş kat.** Kareler beş parçaya bölündü. Bir parçayı, onu hiç görmemiş modeller ölçüyor. Aynı levhanın göründüğü
   kareler ve aralarında 20 saniyeden az olan levhalı kareler hep aynı parçada.
2. **Puanlanmayan kutular.** Yön tabelası, engel işareti, pano, okunmayan levha ve kısa kenarı 10 pikselden küçük levha
   puanlanmıyor. Bulan da kaçıran da ceza almıyor. Bu hoşgörü olmasaydı AP50 0.887 çıkardı.
3. **Eşik dışarıdan.** Güven eşiği ölçülen parçadan değil öteki dört parçadan seçiliyor.
4. **Aralık yere göre.** %95 aralığı kareleri değil yerleri yeniden çekerek bulunuyor. Aynı levhanın on karesi on ayrı
   kanıt değil.

Bir karenin en yakın eğitim karesine uzaklığı ortanca 32 saniye. 10 saniyeden yakın olan 43 kare çıkarılınca AP50 0.917.

## Çalıştırmak

```bash
pip install -r requirements.txt
python scripts/detect_signs.py kare.jpg
python scripts/detect_signs.py video.mkv --start 60 --end 90
```

Modeller depoda ([`weights/`](weights)). GPU gerekmiyor. Dizüstü işlemcide 2560x1440 bir kare 0.6, 4K bir kare 1.2
saniye sürüyor.

Bu sayfadaki bütün sayılar depodaki tablolardan çıkıyor. Yeniden hesaplamak için ne görüntü ne model gerekiyor:

```bash
python scripts/evaluate.py     # results/findings.json
python scripts/tables.py       # tabloları belgelere yazar
pytest
```

Baştan eğitmek için kayıtların kendisi gerekli. Sıra: `extract_frames.py`, `label.py`, `native_frames.py`,
`track_labels.py`, `match_scenes.py`, `make_folds.py`, `make_tiles.py`, `train_detector.py`, `audit.py`,
`tighten_boxes.py`, `train_classifier.py`. Her betiğin başında ne yaptığı ve neden öyle yaptığı yazıyor.

## Depoda ne var

| | |
|---|---|
| `data/frames/*.txt` | 788 karenin etiketleri, YOLO biçiminde |
| `data/signs.csv`, `data/folds.csv` | hangi kutular aynı levha, hangi kare hangi parçada |
| `data/audit.csv`, `data/sources.csv` | denetimin kararları, her kutunun kaynağı |
| `data/v1_labels.csv` | ilk sürümün kutuları, dokunulmamış |
| `results/*.csv` | modellerin görmedikleri karelere verdiği cevaplar |
| `weights/` | yayımlanan iki model |
| [`docs/etiketleme-kilavuzu.md`](docs/etiketleme-kilavuzu.md) | neye levha deniyor, kutu nereye çiziliyor, sınıflar |
| [`docs/dedektor-olcumleri.md`](docs/dedektor-olcumleri.md) | ilk sürümün ölçümleri, olduğu gibi |

Görüntüler depoda yok, çünkü karelerde plaka ve yüz var.

## Sınırlar

- Üç kayıt, tek şehir, iki saat. Başka bir kamerada ya da başka bir şehirde ne yapacağı ölçülmedi. Eleme de bu
  kayıtların tabelalarından ve lambalarından öğrenildi.
- Ne insanın ne de bir modelin fark ettiği levha hâlâ etiketsiz. Buradaki hiçbir sayıda yok, o yüzden bulunan levha
  oranı biraz iyimser.
- Sayılar eğitimden eğitime oynuyor. Dedektör aynı tarifle iki kez eğitilince toplam AP50 0.925 ve 0.916 çıktı, yağmurda
  0.905 ve 0.874. Tablodaki aralık bunu içermiyor ([ayrıntısı](docs/olcumler.md#aynı-tarif-iki-kez)).
- 5 ayrı levhası olmayan sınıf desteklenmiyor. `?` cevabı bunlar için var ama her zaman gelmiyor, %49 oranında geliyor.
- Az örnekli sınıflar zayıf. Desteklenen 28 sınıftan `tek_yon` ve `viraj` ölçümde bir kez bile doğru adlanmadı ([sınıf
  sınıf](docs/olcumler.md#adını-koymak)).
- Hız sınırı levhasının rakamı okunmuyor, yalnızca hız sınırı olduğu söyleniyor.
- Gerçek zamanlı değil.

## Lisans

Kod ve etiketler [MIT](LICENSE). Dedektör Ultralytics YOLOv8n'den türetildi, `weights/detector.pt` bu yüzden AGPL-3.0.

## English

A Turkish traffic sign dataset and a two-stage recogniser. The detector finds places that look like a sign. The second
model looks at each of them closely and names the sign, answers `?` when it is not on its list, or throws the place out.
788 labelled frames from three dashcam recordings, 1018 scored signs, daylight, rain and night. Every frame is judged by
models that have never seen any of its signs, not even in another frame.

<!-- tablo:result -->
|  | frames | signs | AP50 | signs found | boxes that are signs |
| --- | ---: | ---: | ---: | ---: | ---: |
| daylight | 462 | 640 | 0.943 | 87% | 95% |
| rain | 182 | 242 | 0.874 | 76% | 87% |
| night | 144 | 136 | 0.864 | 80% | 83% |
| **all** | 788 | 1018 | **0.916** (0.891 to 0.940) | 84% | 91% |
<!-- /tablo -->

The second model knows 28 classes and names 930 signs with an accuracy of 0.909.

**What the first version got wrong.** It reported 0.515 and concluded that the model is weak in rain and at night.
Version 2 looked at the labels first. A third of the signs had no label, so a model that found one was punished for it.
Boxes drawn by hand for the same sign in two frames overlapped by only 0.62 in the median, while AP50 cuts off at 0.50.
Scored against those labels, a perfect answer would have found 73% of the boxes, and 52% of what it said would have
counted as wrong. Besides, 291 of the 717 boxes had a name that was missing from the class list. With corrected labels
the first model scores 0.389 on its own test frames. The new one scores 0.968 there, which is above its average of
0.916.

**What the label check was also good for.** In 4,521 places the answer was "not a sign": shop signs, tail lights, the
backs of other signs. They taught the second model to say *no sign here*, and that alone moves AP50 from 0.813 to 0.916.

Every number here is computed from tables in this repository (`python scripts/evaluate.py`), no images or models needed.
The images are not published because they show licence plates and faces. Code and labels are MIT, the detector weights
are derived from Ultralytics YOLOv8n and therefore AGPL-3.0.
