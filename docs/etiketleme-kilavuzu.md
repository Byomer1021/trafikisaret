# Etiketleme Kılavuzu

Bu kuralların amacı **tutarlılık**. Aynı işaret iki karede farklı kurallarla
etiketlenirse model çelişkili sinyal öğrenir ve metrikler yanıltıcı çıkar.

```bash
.venv\Scripts\python.exe scripts\label.py
.venv\Scripts\python.exe scripts\label.py --start 150     # 151. kareden devam
.venv\Scripts\python.exe scripts\label.py --only-empty    # bos isaretlenenleri gozden gecir
```

## Tuşlar

| Tuş | İş |
|---|---|
| sol tık + sürükle | kutu çiz |
| `0`-`9` | ilk on sınıfı doğrudan seç |
| **`w` / `s`** | **sınıf listesinde gez — 10 üstü sınıflara böyle ulaşılır** |
| `z` | son kutuyu geri al |
| `n` / `p` | sonraki / önceki kare |
| `d` | bu karede işaret yok, ilerle |
| `+` / `-` | yakınlaştır / uzaklaştır |
| ok tuşları | kaydır (yakınlaştırılmışken) |
| `q` | kaydet ve çık |

Model önerisiyle çalışırken (`--suggest`) üç tuş daha:

| Tuş | İş |
|---|---|
| `a` | seçili öneriyi **senin seçtiğin sınıfla** kabul et |
| `r` | seçili öneriyi reddet |
| `t` | sonraki öneriye geç |

Sınıf listesi ekranın sağ şeridinde duruyor, seçili olan yeşil vurgulu.
Ezberlemene gerek yok. **Sınıf tuşlarıyla komut tuşları ayrı**: `d` ve `n`
yalnızca komut, sınıf değil.

> Tuş haritası üç kez bozuldu, üçü de ayrı sebepten:
>
> 1. Başta harfler de sınıf tuşuydu ve çakışıyordu — 13. sınıf `d` (işaret yok),
>    23. sınıf `n` (sonraki kare). Yönlendirme tabelası seçmeye çalışan her tuş
>    basışı kareyi atlıyordu. İlk oturumda 10 üstü hiçbir sınıfın
>    kullanılamamasının sebebi buydu.
> 2. Düzeltme sınıf gezinmesini `[` `]` üzerine aldı; Türkçe klavyede bu tuşlar
>    AltGr istiyor, yani pratikte hiç basılamadılar. Şimdi `w` / `s`, köşeli
>    parantezler takma ad olarak duruyor.
> 3. Ok tuşları hiçbir zaman kaydırmadı. ASCII olmayan tuşta karakter boş string
>    oluyor ve Python'da boş string her şeyin alt dizisi — yakınlaştırma testi
>    hep doğru dönüyordu. Aynı hata rakam dalında da vardı ve sınıfı sessizce
>    sıfırlıyordu.
>
> `tests/test_keys.py` üçünü de kapsıyor. Üçünden ikisi ancak birileri
> etiketlemeye oturup klavyeyi ölü bulunca fark edildi.

---

## Model önerileri

`preannotate.py` kesikli sarı kutular üretiyor. Bunlar **etiket değil, tahmin**;
onaylamadığın hiçbiri diske yazılmaz ve sınıfı her zaman sen veriyorsun —
dedektör sınıf bağımsız, "burada bir şey var" demekten fazlasını bilmiyor.

**Öneride sınıf bilgisi YOK.** Dedektör sınıf bağımsız; sana yalnızca
"burada bir şey var" diyor. `a`'ya bastığında kutu **o an senin seçili olan
sınıfınla** kaydedilir. Yani öneri kutusu doğru levhanın üstündeyse önce
sınıfı seç, sonra `a`. Kutunun yanındaki yazı zaten hangi sınıfın
atanacağını gösteriyor.

> İlk kullanımda bu yanlış anlaşıldı: kullanıcı ekrandaki sınıf adını
> "modelin tahmini" sanıp önerilerin %80'ini reddetti ve kutuları elle
> çizdi. Veri bozulmadı (elle çizilen kutu daha sıkı çıkıyor) ama iş
> gereksiz uzadı.

**Önerilere güvenme.** İlk ölçümde 43 önerinin ancak 10'u gerçek levhaydı;
model Redbull logosuna, Shell tabelasına, araba stop lambasına, servis
aracındaki "OKUL TAŞITI" yazısına da kutu attı. Öğrendiği şey henüz "trafik
işareti" değil, "kırmızı kontrastlı dikdörtgen" — projenin başında renk
sezgiselini çökerten hatanın aynısı.

Öneri iki işe yarıyor: **gözünü doğru yere çekiyor** ve gerçek levhalarda
**kutuyu hazır getiriyor**. Kutu gevşekse `r` ile at, kendin çiz. Sıkı kutu
gevşek kutudan değerli.

**Öneri gelmemesi "levha yok" demek değil.** Ölçülen duyarlık ~%66; her üç
levhadan birini model hiç görmüyor. Kareye yine de bakman gerek.

---

## Neyi etiketle

**Sadece trafik işaretleri.** Yani karayolu otoritesinin koyduğu, sürücüye
kural veya bilgi veren levhalar: yasaklayıcı (kırmızı daire), uyarı (üçgen),
mecburi (mavi daire), bilgi (mavi dikdörtgen), yönlendirme (yeşil/mavi tabela),
dur, yol ver.

**Etiketleme:**

- Dükkân tabelası, bilbord, afiş, reklam panosu
- Trafik ışığı (bu proje işaret tanıma; ışık ayrı bir problem)
- Sokak adı levhaları
- Park otomatı, bariyer, dubalar
- Aracın kendi göstergeleri, cam çıkartmaları

Bu ayrım projenin özü. İlk kare seçme denemesi tam da ticari tabelaları trafik
işaretinden ayıramadığı için çöktü — modelin öğrenmesi gereken şey bu.

---

## Kutu nasıl çizilir

**Sadece levha yüzeyi.** Direk, ayak, montaj aparatı kutuya girmez.

**Sıkı çiz.** Levhanın dış kenarına değecek şekilde; etrafında boşluk bırakma.

**Birden fazla levha üst üsteyse ayrı ayrı kutula.** Aynı direkte üç levha
varsa üç kutu. Tek bir levhanın altındaki ek plaka (ör. "75 m") o levhaya
dahil değil, ayrı kutu ya da atlanır.

---

## Ne zaman atla

- **12 pikselden küçük** — araç zaten kabul etmiyor. Okunamayan işaret
  sınıflandırılamaz ve eğitimi bozar.
- **Yarısından fazlası kapalı** — ağaç, araç veya direk arkasında kalmışsa.
- **Tanınamayacak kadar bulanık** — hareket bulanıklığı ya da yağmur damlası
  yüzünden ne olduğu seçilemiyorsa.
- **Kadrajın kenarında kesilmiş** — yarısı görüntü dışındaysa.

Şüphedeysen **atla**. Yanlış etiket, eksik etiketten pahalıdır.

---

## İşaretsiz kareler

Karede hiç trafik işareti yoksa **`d` tuşuna bas.** Bu boş bir `.txt` dosyası
yazar ve o kare **negatif örnek** olur.

Bu önemli: model ticari tabelayı trafik işaretinden ayırmayı tam da bu
karelerden öğrenecek. Boş dosya, dosya olmamasından farklıdır — dosya yoksa
kare işlenmemiş sayılır.

---

## Sınıf seçimi

`data/classes.txt` başlangıç listesi, **kesin değil**. Kural:

- Emin olduğun sınıfı seç.
- Listede yoksa **`diger`** kullan, sonra listeye eklenir.
- Hız sınırı levhalarının hepsi `hiz_siniri` — rakam ayrımı sonra yapılabilir,
  şimdi sınıf sayısını şişirmenin anlamı yok.
- **Sınıf numaraları asla değişmez.** Yeni sınıf sona eklenir; ortadan
  çıkarılırsa bütün etiketler bozulur.

Etiketleme bittiğinde dağılıma bakılıp **asgari 15 örnek** eşiği uygulanacak.
Altında kalan sınıflar `diger`e düşecek ya da desteklenmediği açıkça yazılacak.
Bu karar veriden çıkacak, şimdiden verilmeyecek.

---

## Karıştırılan işaretler

**Temel kural: işaretin ne OLDUĞUNU etiketle, sürücü için ne anlama geldiğini
değil.**

Modele öğrettiğimiz şey anlam değil görüntü. Görsel olarak tamamen farklı iki
levhayı "ikisi de aynı şeyi söylüyor" diye tek etiket altına koyarsak
sınıflandırıcıya çelişki öğretmiş oluruz — sonra da ayıramadığı için suçlarız.

### Dur ve yol ver ayrı

| İşaret | Şekil | Sınıf |
|---|---|---|
| Sekizgen, kırmızı zemin, beyaz "DUR" | sekizgen | `dur` |
| Ters üçgen, beyaz zemin, kırmızı kenar | ters üçgen | `yol_ver` |

İkisi de "öncelik ver" demek ama biri tam duruşu mecbur kılıyor, diğeri
kılmıyor. Görüntüleri de tamamen farklı. Ayrı kalacaklar.

### Ters üçgen kural, düz üçgen uyarı

- **Ters üçgen** (tepesi aşağı) → `yol_ver`. Tanzim işareti, kural veriyor.
- **Düz üçgen** (tepesi yukarı, kırmızı kenar) → uyarı işareti. İçindeki
  sembole göre `yaya_gecidi_uyari`, `okul_gecidi`, `kasisli_yol`, `viraj`,
  `isikli_isaret_uyari` ya da `diger_uyari`.

Kavşak geometrisi çizili düz üçgenler (T, Y, yandan yol katılımı) `diger_uyari`.

### Diğer sık karışanlar

- **Park yasak** (kırmızı daire, tek çapraz çizgi) ile **duraklama ve park
  yasak** (iki çapraz çizgi) farklı sınıflar.
- **Girişi olmayan yol** (kırmızı daire, ortasında beyaz yatay çubuk) ile
  **taşıt giremez** (tamamen kırmızı daire, içi boş) farklı. İlki `girisi_olmayan_yol`.
- **Mavi daire = mecburi** (yapmak zorundasın), **kırmızı daire = yasak**.
  Renk yönü belirliyor.
- Hız sınırı levhalarının hepsi `hiz_siniri` — rakama göre ayırmıyoruz.

Emin olamadığın bir levhada `diger` kullan ve bana sor; sınıf listesi sona
ekleme yapılarak büyüyebilir.

---

## Hedef

İlk oturum için **40-50 kare**. O kadarı önyükleme modelini eğitmeye yeter;
sonraki partiler model ön-işaretleyeceği için belirgin hızlanır.

Toplam bütçe ~5 saat, hedef 600-800 kutu. Kaç kutu çıktığını araç kapanışta
raporluyor.
