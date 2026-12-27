# Ölçümler

Bu belgedeki tabloları `scripts/tables.py` yazıyor, elle değiştirilmiyor. Sayılar `results/findings.json` dosyasından
geliyor, o da depodaki etiketlerden ve modellerin görmedikleri karelere verdiği cevaplardan. Ölçünün kuralları
[README'de](../README.md#nasıl-ölçülüyor).

## Levhayı bulmak

<!-- tablo:sonuc -->
|  | kare | levha | AP50 | bulunan levha | levha çıkan kutu |
| --- | ---: | ---: | ---: | ---: | ---: |
| gündüz | 462 | 640 | 0.943 | %87 | %95 |
| yağmur | 182 | 242 | 0.874 | %76 | %87 |
| gece | 144 | 136 | 0.864 | %80 | %83 |
| **hepsi** | 788 | 1018 | **0.916** (0.891 ile 0.940) | %84 | %91 |
<!-- /tablo -->

Örtüşme şartı gevşetilip 0.30 yapılınca AP 0.926, sıkılaştırılıp 0.75 yapılınca 0.784. Aynı karelerde hiç eğitilmemiş
hazır modelin (Open Images) AP50'si 0.199.

Levha başına bakınca: 848 ayrı levhanın %83 kadarı en az bir karede bulunuyor.

### Elemenin payı

Aynı dedektör kutuları iki kez puanlandı. Önce yalnız dedektörün güveniyle, sonra bu güven ikinci modelin "burada levha
var" olasılığıyla çarpılarak. Eşik iki durumda da öteki dört kattan seçildi:

<!-- tablo:eleme -->
| yalnız dedektör → elemeyle | AP50 | bulunan levha | levha çıkan kutu | karede yanlış kutu |
| --- | ---: | ---: | ---: | ---: |
| gündüz | 0.882 → 0.943 | %79 → %87 | %90 → %95 | 0.12 → 0.07 |
| yağmur | 0.709 → 0.874 | %64 → %76 | %69 → %87 | 0.38 → 0.15 |
| gece | 0.733 → 0.864 | %72 → %80 | %62 → %83 | 0.42 → 0.16 |
| **hepsi** | 0.813 → 0.916 | %74 → %84 | %80 → %91 | 0.24 → 0.10 |
<!-- /tablo -->

AP50'deki kazanç 0.103, %95 aralığı 0.079 ile 0.136. İkinci model aynı sokağın tabelalarını ezberlemiş olabilir mi? Öyle
olsaydı kazanç, eğitim karesine yakın kareler çıkarılınca erirdi. 10 saniyeden yakın olanlar çıkarılınca 0.101.

Reddetmenin örnekleri denetimde "levha değil" denen yerler. Bugünkü bir etikete değenler kullanılmıyor, ölçülen katın
karelerindekiler de o katın modeline gösterilmiyor. Bu örnekler üç kayıttan geliyor, başka bir şehrin tabelalarında ne
olacağı ölçülmedi.

### Aynı tarif iki kez

Dedektörler, üçüncü denetim turundan önceki etiketlerle bir kez daha eğitilmişti. Ayarlar aynıydı, eğitim etiketleri
biraz farklı. İki koşu da bugünkü etiketlerle ölçüldü, kutularını aynı ikinci model okudu:

<!-- tablo:iki_kosu -->
| AP50 | yalnız dedektör, önceki koşu | bu koşu | elemeyle, önceki koşu | bu koşu |
| --- | ---: | ---: | ---: | ---: |
| 1. kat | 0.829 | 0.797 | 0.913 | 0.926 |
| 2. kat | 0.800 | 0.818 | 0.896 | 0.876 |
| 3. kat | 0.913 | 0.794 | 0.950 | 0.949 |
| 4. kat | 0.772 | 0.860 | 0.929 | 0.915 |
| 5. kat | 0.826 | 0.834 | 0.946 | 0.935 |
| gündüz | 0.867 | 0.882 | 0.940 | 0.943 |
| yağmur | 0.728 | 0.709 | 0.905 | 0.874 |
| gece | 0.795 | 0.733 | 0.887 | 0.864 |
| **hepsi** | 0.816 | 0.813 | 0.925 | 0.916 |
<!-- /tablo -->

Yalnız dedektörde tek bir kat 0.119 oynayabiliyor. Eleme bunun çoğunu alıyor: kat başına en büyük fark 0.020, koşul
başına 0.031, toplamda 0.009. İkinci model iki koşuda da aynı olduğu için onun kendi oynaması burada görünmüyor.
README'deki %95 aralığı hangi yerlerin ölçüldüğünü hesaba katıyor, eğitimin kendi oynamasını katmıyor. Bu yüzden iki
koşul arasındaki küçük bir farka anlam yüklememek gerekiyor.

### Boya göre

<!-- tablo:boy -->
| kısa kenar (1920 genişlikte piksel) | levha | bulunan |
| --- | ---: | ---: |
| 10 ile 15 | 256 | %71 |
| 15 ile 25 | 331 | %87 |
| 25 ile 40 | 205 | %89 |
| 40+ | 226 | %88 |
<!-- /tablo -->

### İlk sürümün test kareleri

<!-- tablo:ayni_kareler -->
| AP50, 92 kare, 103 levha | ilk sürüm | bu sürüm, yalnız dedektör | bu sürüm |
| --- | ---: | ---: | ---: |
| gündüz | 0.423 | 0.950 | 0.993 |
| yağmur ve gece | 0.317 | 0.575 | 0.877 |
| **hepsi** | 0.389 | 0.804 | 0.968 |
<!-- /tablo -->

İki sürüm arasındaki AP50 farkının %95 aralığı 0.465 ile 0.719. Yeni sürümün bu karelerdeki sayısı kendi ortalamasının
üstünde. Bölme bugünkü modellerin eğitiminde hiç kullanılmıyor, aynı levha iki tarafta değil ve eğitim karesine 10
saniyeden yakın olanlar çıkarılınca sayı aynı kalıyor. Yani sızıntı izi yok, bu parça yeni sürüme kolay gelmiş.

Bu karelerdeki 75 eski kutunun 22 tanesi, ilk sürümün eğitiminde de görünen bir levhaya aitti. O sürüm kareleri rastgele
bölmüştü, aynı levhanın iki karesi iki tarafa düşebiliyordu.

## Adını koymak

28 sınıf, en az 5 ayrı levhası olanlar. Her kırpmayı, o levhayı hiçbir karede görmemiş model adlandırdı. Hep en sık
sınıfı söyleyen biri 0.154 doğruluk alırdı. Listede olmayan 88 levhanın %49 kadarına `?` dendi. 10 pikselden küçük
levhalar eğitime giriyor ama tabloda yok, o yüzden bir sınıfın karşısında 5'ten az levha görünebiliyor.

<!-- tablo:siniflar -->
| sınıf | ayrı levha | kutu | doğru adlanan | o ad söylendiğinde doğru |
| --- | ---: | ---: | ---: | ---: |
| `yaya_gecidi` | 123 | 143 | %99 | %93 |
| `viraj_paneli` | 130 | 139 | %99 | %96 |
| `diger_uyari` | 65 | 88 | %89 | %84 |
| `hiz_siniri` | 74 | 84 | %93 | %91 |
| `kasisli_yol` | 46 | 47 | %96 | %94 |
| `yol_ver` | 34 | 47 | %94 | %96 |
| `girisi_olmayan_yol` | 27 | 35 | %100 | %97 |
| `yandan_gidiniz` | 29 | 30 | %97 | %94 |
| `yaya_gecidi_uyari` | 25 | 29 | %83 | %83 |
| `dur` | 11 | 26 | %96 | %83 |
| `duraklama_park_yasak` | 23 | 24 | %92 | %96 |
| `u_donusu_yasak` | 24 | 24 | %75 | %82 |
| `kasis_paneli` | 20 | 23 | %96 | %88 |
| `ana_yol` | 16 | 22 | %100 | %100 |
| `sola_donulmez` | 10 | 19 | %95 | %72 |
| `kamyon_giremez` | 13 | 17 | %76 | %87 |
| `ada_etrafinda_donunuz` | 16 | 16 | %88 | %88 |
| `ileri_ve_yana_mecburi` | 9 | 16 | %81 | %68 |
| `saga_donulmez` | 13 | 16 | %69 | %48 |
| `isikli_isaret_uyari` | 13 | 13 | %77 | %91 |
| `park_yasak` | 11 | 13 | %100 | %100 |
| `tek_yon` | 5 | 13 | %0 |  |
| `saga_mecburi` | 8 | 12 | %83 | %91 |
| `iki_yonlu_yol` | 8 | 11 | %100 | %69 |
| `ileri_mecburi` | 4 | 7 | %71 | %38 |
| `viraj` | 6 | 6 | %0 | %0 |
| `durak` | 5 | 5 | %100 | %100 |
| `hastane` | 5 | 5 | %20 | %33 |
<!-- /tablo -->

En sık karışanlar:

<!-- tablo:karisan -->
| levha | modelin dediği | kutu |
| --- | --- | ---: |
| `saga_donulmez` | `sola_donulmez` | 5 |
| `yaya_gecidi_uyari` | `diger_uyari` | 5 |
| `viraj` | `diger_uyari` | 4 |
| `tek_yon` | `ileri_mecburi` | 4 |
| `hiz_siniri` | `?` | 3 |
| `kamyon_giremez` | `saga_donulmez` | 3 |
| `tek_yon` | `ileri_ve_yana_mecburi` | 3 |
| `diger_uyari` | `yaya_gecidi` | 3 |
| `hiz_siniri` | `u_donusu_yasak` | 3 |
| `isikli_isaret_uyari` | `diger_uyari` | 3 |
<!-- /tablo -->

## Etiketler

<!-- tablo:ilk_kutular -->
| ilk sürümün 717 kutusu | kutu |
| --- | ---: |
| adı doğruydu | 375 |
| doğru adı o günkü listede yoktu | 291 |
| adı yanlıştı | 38 |
| levha değildi ya da okunmuyordu | 9 |
| aynı levhaya ikinci kez çizilmişti | 4 |
<!-- /tablo -->

Bugünkü etiketlerde 1664 kutu var. 1096 tanesi levha, gerisi puanlanmayan sınıflar. Levhaların 78 tanesi 10 pikselden
küçük olduğu için puanlanmıyor, geriye 1018 kalıyor.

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

Dedektörün gösterdiği yerlerin kaçında unutulmuş bir levha çıktı? Dedektörün güvenine göre, tur tur:

<!-- tablo:verim -->
| modelin güveni | 3. tur | 5. tur |
| --- | ---: | ---: |
| 0.50 ve üstü | 24 / 480 (%5.0) | 8 / 257 (%3.1) |
| 0.30 ile 0.50 | 16 / 584 (%2.7) | 3 / 340 (%0.9) |
| 0.20 ile 0.30 | 7 / 576 (%1.2) | bakılmadı |
| 0.10 ile 0.20 | 5 / 1114 (%0.4) | bakılmadı |
<!-- /tablo -->

İkinci ve dördüncü turda yerleri model değil video takibi göstermişti. Beşinci turun dedektörleri ilk dört turun
etiketleriyle eğitildi ve ölçülen dedektörler bunlar. Tablo dedektörün gösterdiği yerlerde geriye ne kaldığını
anlatıyor, hiçbir modelin göstermediği levhalar için bir şey söylemiyor.

Altıncı turda yerleri ikinci model seçti. Dedektörün en zayıf kutularına kadar indi, bir de kareyi yarı boya küçültüp
tarayan ve sonradan bırakılan bir denemeye baktı. Levha dediği ama etiketi olmayan 394 yerin 19 tanesi levha çıktı. Bu
yerlerde yazan sayı dedektörün güveni değil ikinci modelin olasılığı, o yüzden tur yukarıdaki tabloda yok. Dedektörler
bu turdan önce eğitilmişti, ikinci model sonra.

Modellerin gösterdiği levhalarla modelleri ölçmek puanı şişirir mi?

<!-- tablo:kim_bulmustu -->
| levhayı kim bulmuştu | levha | kısa kenar, ortanca piksel | bulunan |
| --- | ---: | ---: | ---: |
| insan, ilk sürümde | 684 | 26 | %90 |
| sonradan bir model | 306 | 16 | %73 |
<!-- /tablo -->

Şişirmiyor. Son iki turda ölçülen modellerin kendisinin gösterdiği 22 levha puanlanmasa AP50 0.923, herhangi bir modelin
gösterdiklerinin hiçbiri puanlanmasa 0.930 olurdu.

### Kutular ne kadar oturuyor?

Bir levhanın iki karedeki kutusu ayrı ayrı çizildi. Birini video takibiyle ötekinin karesine taşıyınca üst üste
binmeleri gerekir, binmiyorsa en az biri levhaya oturmuyor demektir.

178 çiftte ortanca örtüşme elle çizilen kutularda 0.62, bugünkülerde 0.95. 0.50'nin altında kalan çiftler %26 iken %3
oldu. Oturtma yöntemi araları 2 saniyeden kısa çiftlere bakılarak seçildi. Seçimde kullanılmayan 43 çiftte sayılar aynı:
0.61 iken 0.96.
