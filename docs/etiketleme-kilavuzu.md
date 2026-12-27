# Etiketleme Kılavuzu

Bu kuralların amacı **tutarlılık**. Aynı işaret iki karede farklı kurallarla
etiketlenirse model çelişkili sinyal öğrenir ve metrikler yanıltıcı çıkar. İlk
sürümde tam da bu oldu, neyin karıştığı aşağıda [ayrı bir bölümde](#ilk-turda-karışanlar).

```bash
python scripts/label.py                 # data/frames altındaki kareler
python scripts/label.py --start 150     # 151. kareden devam
python scripts/label.py --only-empty    # boş işaretlenenleri gözden geçir
```

## Tuşlar

| Tuş | İş |
|---|---|
| sol tık + sürükle | kutu çiz |
| `0`-`9` | ilk on sınıfı doğrudan seç |
| **`w` / `s`** | **sınıf listesinde gez, 10 üstü sınıflara böyle ulaşılır** |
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

> Tuş haritası üç kez bozuldu, üçü de ayrı sebepten:
>
> 1. Başta harfler de sınıf tuşuydu ve komutlarla çakışıyordu. 13. sınıf `d`
>    (işaret yok), 23. sınıf `n` (sonraki kare). Yönlendirme tabelası seçmeye
>    çalışan her tuş basışı kareyi atlıyordu.
> 2. Düzeltme sınıf gezinmesini `[` `]` üzerine aldı. Türkçe klavyede bu tuşlar
>    AltGr istiyor, yani pratikte hiç basılamadılar.
> 3. Ok tuşları hiçbir zaman kaydırmadı. ASCII olmayan tuşta karakter boş metin
>    oluyor ve Python'da boş metin her şeyin alt dizisi, yani yakınlaştırma testi
>    hep doğru dönüyordu.
>
> `tests/test_label_tool.py` üçünü de kapsıyor.

## Neyi etiketle

**Yalnızca trafik işaretleri.** Karayolu otoritesinin koyduğu, sürücüye kural ya
da bilgi veren levhalar: yasaklayıcı (kırmızı daire), uyarı (üçgen), mecburi
(mavi daire), bilgi (mavi dikdörtgen), panolar, dur, yol ver.

**Etiketleme:**

- Dükkân tabelası, bilbord, afiş, reklam panosu
- Trafik ışığı (bu proje işaret tanıma, ışık ayrı bir problem)
- Sokak adı levhaları
- Park otomatı, bariyer, dubalar
- Aracın kendi göstergeleri, cam çıkartmaları

Bu ayrım projenin özü. İlk kare seçme denemesi tam da ticari tabelaları trafik
işaretinden ayıramadığı için çöktü.

## Kutu nasıl çizilir

**Sadece levha yüzeyi.** Direk, ayak, montaj aparatı kutuya girmez.

**Sıkı çiz.** Kutu levhanın dış kenarına değsin. Birkaç piksellik kayma uzaktaki
levhada ölçüyü bozuyor. Kenarı `scripts/tighten_boxes.py` sonradan oturtuyor ama
çok gevşek kutuda yandaki nesneyi seçebiliyor.

**Üst üste levhaları ayrı ayrı kutula.** Aynı direkte üç levha varsa üç kutu.

**Ek plaka levhaya dahil değil.** Üçgenin altındaki "200 m", yasağın altındaki
turuncu "araç çekilir" plakası, kamyon yasağının altındaki açıklama kutuya
girmez. Levha beyaz bir zemine basılmışsa (duraklama yasağında sık) kutu beyaz
zeminin kenarına oturur.

## Atlama, `belirsiz` yaz

İlk sürümün kılavuzu "okunmuyorsa atla" diyordu. Sonuç şu oldu: orada bir levha
var, etiketi yok, onu bulan model yanlış yapmış sayılıyor. Şimdi böyle bir yere
kutu çizilip `belirsiz` yazılıyor. Bu sınıf ne eğitime ne ölçüye giriyor.

`belirsiz` olacaklar:

- hareket, yağmur ya da uzaklık yüzünden ne olduğu seçilemeyen levha
- yarısından fazlası kadraj dışında ya da bir şeyin arkasında kalan levha

Kısa kenarı 10 pikselden (1920 genişlikteki karede) küçük levhaya da çizilebilir,
adı yazılabilir. Ölçü onları kendiliğinden dışarıda bırakıyor.

## İşaretsiz kareler

Karede hiç trafik işareti yoksa **`d` tuşuna bas.** Bu boş bir `.txt` dosyası
yazar ve o kare **negatif örnek** olur. Boş dosya, dosya olmamasından farklı:
dosya yoksa kare işlenmemiş sayılır.

## Sınıflar

**Temel kural: işaretin ne OLDUĞUNU etiketle, sürücü için ne anlama geldiğini
değil.** Modele öğrettiğimiz şey anlam değil görüntü. Görsel olarak farklı iki
levhayı "ikisi de aynı şeyi söylüyor" diye tek ada koyarsak sınıflandırıcıya
çelişki öğretmiş oluruz, sonra da ayıramadığı için suçlarız.

**Sınıf numaraları asla değişmez.** Yeni sınıf listenin sonuna eklenir.

| Sınıf | Nasıl görünür |
|---|---|
| `dur` | kırmızı sekizgen |
| `yol_ver` | ters üçgen (tepesi aşağı) |
| `girisi_olmayan_yol` | dolu kırmızı daire, ortasında beyaz yatay çubuk |
| `park_yasak` | mavi zemin, kırmızı çember, **tek** çapraz |
| `duraklama_park_yasak` | mavi zemin, kırmızı çember, **iki** çapraz |
| `sola_donulmez`, `saga_donulmez`, `u_donusu_yasak` | kırmızı çember, üstü çizili ok |
| `hiz_siniri` | kırmızı çember içinde rakam, rakama göre ayrılmıyor |
| `kamyon_giremez` | kırmızı çember içinde kamyon |
| `ileri_mecburi`, `saga_mecburi`, `sola_mecburi` | **mavi daire**, tek ok |
| `yandan_gidiniz` | mavi daire, aşağı çapraz ok (↘ ya da ↙) |
| `ileri_ve_yana_mecburi` | mavi daire, ikiye ayrılan ok |
| `ada_etrafinda_donunuz` | mavi daire, dönen üç ok |
| `yaya_gecidi_uyari` | kırmızı kenarlı **üçgen**, içinde yaya |
| `yaya_gecidi` | **mavi kare**, içinde beyaz üçgen ve yaya (iki çocuklu olanı da) |
| `okul_gecidi` | üçgen, içinde iki çocuk |
| `kasisli_yol` | üçgen, içinde tümsekler |
| `kasis_paneli` | üstünde tümsek ve "KASİS" yazan beyaz dikdörtgen |
| `viraj` | üçgen, içinde kıvrılan ok |
| `viraj_paneli` | kırmızı beyaz ok uçlu (`<` `>`) pano |
| `isikli_isaret_uyari` | üçgen, içinde trafik ışığı |
| `diger_uyari` | öteki üçgenler: yandan katılım, daralan yol, ünlem |
| `tek_yon` | mavi dikdörtgen, beyaz ok |
| `iki_yonlu_yol` | mavi kare, ters yönlü iki ok |
| `ana_yol` | sarı eşkenar dörtgen |
| `otopark`, `hastane`, `durak` | mavi kare, P / H / D |
| `diger` | trafik işareti, bu listede yok |
| `yonlendirme` | yer adı ve ok taşıyan tabelalar, **puanlanmaz** |
| `engel_isareti` | sarı siyah çizgili engel levhası, **puanlanmaz** |
| `pano` | birkaç levhayı taşıyan pano ya da ek plaka, **puanlanmaz** |
| `belirsiz` | levha ama ne olduğu seçilemiyor, **puanlanmaz** |

Panonun üzerindeki levhalar okunuyorsa ayrıca tek tek kutulanır.

Emin olmadığın sınıfta `diger` değil `belirsiz` kullan. `diger` "ne olduğunu
gördüm, listede yok" demek.

## İlk turda karışanlar

İlk sürüm listesinde bazı levhaların adı yoktu ve yerlerine en yakın görünen ad
yazıldı. Aynı levha bir karede bir ada, sonrakinde başka bir ada gitti.

- **Mavi kare yaya geçidi levhası** `yaya_gecidi_uyari` yazılmıştı. Oysa o ad
  üçgen uyarı levhasının. Biri "burada geçit var", öteki "ileride geçit var"
  diyor ve hiç benzemiyorlar.
- **Kasis paneli** `kasisli_yol` altındaydı, o da üçgen.
- **Ok uçlu viraj panoları** `viraj` altındaydı, o da üçgen.
- **Refüj ucundaki mavi ↘ levhası**, tek yön levhası ve iki yönlü yol levhası
  `ileri_mecburi`, `saga_mecburi` ve `yonlendirme` arasında dağılmıştı.

Bunların hepsi ayrı sınıf oldu, eski etiketler tek tek bakılarak taşındı.

## Etiketleri gözden geçirmek

```bash
python scripts/audit.py show                      # bütün levhalar, kutusu çizili, tablo halinde
python scripts/audit.py show --kind viraj_paneli  # tek sınıf
```

Tablolar `data/audit/` altına düşüyor, bir tabloda 84 levha var. Yanlış ad ya da
kaymış kutu yan yana durunca hemen seçiliyor. Hangi kareden geldiği aynı
klasördeki `shown.csv` içinde yazıyor, düzeltmesi `label.py` ile yapılıyor.

Atlanmış levhaların yerini model gösteriyor ama kararı o vermiyor. Her yere
kırpmasından bakılıyor, levhaysa adı yazılıyor:

```bash
python scripts/audit.py queue results/detections.csv   # modelin bulup etiketin bilmediği yerler
# data/audit/decisions.txt dosyasına kararlar yazılır
python scripts/audit.py apply --round 3
python scripts/tighten_boxes.py                        # yeni kutuları kenara oturt
```

"Levha değil" denen yerler de `data/audit.csv` dosyasına yazılıyor, bir daha
sorulmuyor.

## Model önerileri

`preannotate.py` kesikli sarı kutular üretiyor. Bunlar **etiket değil, tahmin**.
Onaylamadığın hiçbiri diske yazılmaz.

**Öneride sınıf bilgisi yok.** Dedektör sınıf bağımsız, yalnızca "burada bir şey
var" diyor. `a` tuşuna bastığında kutu **o an senin seçili olan sınıfınla**
kaydedilir. Önce sınıfı seç, sonra `a`.

> İlk kullanımda bu yanlış anlaşıldı: ekrandaki sınıf adı "modelin tahmini"
> sanılıp önerilerin %80'i reddedildi ve kutular elle çizildi. Ekrandaki yazı
> o yüzden artık "a → sınıf adı" diyor.

**Öneri gelmemesi "levha yok" demek değil.** Kareye yine de bakman gerek.
