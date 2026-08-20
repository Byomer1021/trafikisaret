# Ön Rapor
## Türkiye Trafik İşareti Veri Seti ve Tanıma Modeli

**Proje türü:** Kişisel portfolyo projesi — ikinci proje
**Hazırlanma tarihi:** 19 Ağustos 2026
**Öncül:** [otonomarac](https://github.com/Byomer1021/otonomarac)

---

## 1. Neden bu proje

İlk proje bir **sistem entegrasyonu** projesiydi: hazır modelleri çalışan bir
algı yığınına bağladı, geometriyi kurdu, nerede bozulduğunu ölçtü. Model
eğitimini ve doğruluk metriklerini (mAP) **bilinçli olarak** kapsam dışı bıraktı
ve bunu gerekçesiyle yazdı.

Bu proje tam da o boşluğu dolduruyor. Gösterdiği beceriler farklı:

| İlk proje | Bu proje |
|---|---|
| Hazır model entegrasyonu | Sıfırdan veri seti + eğitim |
| Geometri ve kalibrasyon | Etiketleme, sınıf dengesizliği, augmentation |
| Katman bazlı gecikme ölçümü | mAP, precision/recall, karışıklık matrisi |
| "mAP anlamsız" — doğruydu | **mAP anlamlı** — asıl metrik |

Aynı kası iki kez göstermek yerine iki farklı kas.

**Ayrıca veri özgün.** Hazır trafik işareti veri setleri başka ülkelerin:
GTSRB Alman, LISA Amerikan, Mapillary karışık ama Türkiye kapsaması zayıf.
Türkiye'ye özgü işaretler ve yerleşim biçimleri kimsede yok. Elimizdeki
kayıtlar bu yüzden tek başına bir değer.

---

## 2. Elimizde ne var — ölçüldü

İlk projenin çekimleri doğrudan kullanılabiliyor:

| Kayıt | Süre | Çözünürlük | Koşul |
|---|---|---|---|
| Maltepe | 75 dk | 2560×1440 | Güneşli gündüz |
| İstanbul yağmur | 18.6 dk | 3840×2160 | Sağanak, sisli |
| İstanbul gece | 26.4 dk | 3840×2160 | Gece + yağmur |

**İşaret yoğunluğu ölçüldü:** yoğun şehir bölümünde 20 saniyede 1-2 trafik
işareti, yani ortalama 10-20 saniyede bir.

| Kaynak | Kullanılabilir süre | Tahmini benzersiz işaret |
|---|---|---|
| Maltepe şehir kısmı | ~40 dk | 120-240 |
| Gece + yağmur | ~44 dk | 130-260 |
| **Toplam** | | **250-500** |

Her işaret yaklaşırken birden çok karede göründüğü için işaret başına 3-5 kare
alınabilir: **750-2500 etiketli kutu.**

**Beklenmedik zorluk:** kadraj dükkân tabelası, bilbord ve siyasi afiş kaynıyor.
Model trafik işaretini ticari tabeladan ayırmak zorunda. Bu hem zorluk hem de
veri setini gerçekçi kılan şey — hazır veri setlerinin çoğunda bu kirlilik yok.

---

## 3. Bağlayıcı kısıt: etiketleme süresi

Bu tür projeleri veri değil **etiketleme emeği** sınırlar. Ayrılan bütçe:
**~5 saat**, yaklaşık **600-800 kutu**.

Bu sayı her şeyi belirliyor ve aşağıdaki mimari kararı zorunlu kılıyor.

---

## 4. Kritik karar: iki aşamalı mimari

**Hedef tam sınıflandırma** — her işareti tek tek tanımak (dur, park yasak,
sola dönülmez, 30 hız sınırı...).

Tek aşamalı bir dedektörle bu **yapılamaz**. 700 kutu 30 sınıfa bölünürse
sınıf başına ~23 örnek düşer ve nadir sınıflar 5'in altında kalır. Eğitim
istatistiksel olarak anlamsız olur.

**Çözüm iki aşama:**

```
Aşama 1 — Tespit (sınıftan bağımsız)
   "Burada bir trafik işareti var"
   → 700 kutunun TAMAMI bu modeli eğitir
   → tek sınıf, bol örnek, sağlam sonuç

Aşama 2 — Sınıflandırma (kırpılmış işaret üzerinde)
   "Bu işaret 'sola dönülmez'"
   → girdi 64×64 kırpılmış görsel, tam kare değil
   → aynı fiziksel işaret farklı karelerde farklı örnek verir
   → augmentation kırpma üzerinde çok daha etkili
   → gerekirse GTSRB üzerinde ön-eğitim, sonra bizim veriyle ince ayar
```

Bu bölünme veriyi verimli kullanmanın yanında **gerçek sistemlerin yaptığı şey**
— tespit ve sınıflandırmayı ayırmak yaygın bir tasarım.

### Sınıf listesi veriyi görmeden yazılmayacak

Sınıflar önceden sabitlenmeyecek. Etiketleme bittikten sonra dağılıma bakılıp
**asgari örnek eşiği** (ör. 15) uygulanacak; altında kalan sınıflar "diğer"e
düşecek ya da desteklenmediği açıkça yazılacak.

Bu, ilk projedeki disiplinin aynısı: **eşik ölçümden çıkar, tahminden değil.**

---

## 5. Kapsam

### Kapsam içi

| Modül | İçerik |
|---|---|
| Kare çıkarma | Videolardan aday karelerin seçilmesi |
| Etiketleme | Kutu + sınıf, tekrarlanabilir bir araçla |
| Veri seti | Eğitim/doğrulama/test ayrımı, dağılım raporu |
| Aşama 1 | Sınıftan bağımsız işaret tespiti |
| Aşama 2 | Kırpma üzerinde sınıflandırma |
| Değerlendirme | mAP, sınıf başına precision/recall, karışıklık matrisi |
| Hata analizi | Hangi sınıflar neden karışıyor |

### Kapsam dışı — bilinçli

- **İlk projeye entegrasyon.** İki proje ayrı kalacak. Birleştirmek ikisini de
  zayıflatır ve ilk projenin en yüksek riskini (kapsam genişlemesi) geri getirir.
- **Gerçek zamanlı çalışma.** Değerlendirme çevrimdışı.
- **Video üzerinde takip.** İşaret takibi ayrı bir problem.
- **Veri setinin yayınlanması.** Kayıtlarda plaka ve yüz var; anonimleştirme
  ayrı bir iş. Model ve kod paylaşılacak, ham veri değil.
- **40+ sınıflı tam Türkiye taksonomisi.** Elimizdeki veri desteklemiyor;
  desteklediği kadarı yapılacak ve sınırı yazılacak.

---

## 6. Plan

Kural ilk projeden aynen devralınıyor: **her aşama sonunda çalışan bir çıktı.**

### Aşama 1 — Kare seçimi ve etiketleme altyapısı
Videolardan aday kare çıkarma, etiketleme aracının kurulması, etiket formatının
sabitlenmesi. **Çıktı:** 50 kare etiketlenmiş, format çalışıyor.

### Aşama 2 — Etiketleme
Asıl emek. **Çıktı:** 600-800 kutu, sınıf dağılımı raporu.

### Aşama 3 — Tespit modeli
Sınıftan bağımsız dedektör eğitimi. **Çıktı:** işaret bulan model, mAP ölçülmüş.

### Aşama 4 — Sınıflandırma modeli
Kırpma üzerinde sınıflandırıcı, gerekirse GTSRB ön-eğitimi.
**Çıktı:** uçtan uca tanıma, karışıklık matrisi.

### Aşama 5 — Değerlendirme ve dokümantasyon
Hata analizi, README, demo. **Çıktı:** sunuma hazır proje.

---

## 7. Başarı kriterleri

- [x] Veri seti dağılımı raporlanmış, sınıf dengesizliği açıkça gösterilmiş
- [x] Tespit modeli mAP ile ölçülmüş, ayrı bir test kümesinde
- [x] Sınıflandırıcı sınıf başına precision/recall ile raporlanmış
- [x] Hangi sınıfların desteklenmediği ve neden, açıkça yazılmış
- [x] Karışıklık matrisi ve hata analizi mevcut

**Ek kriter, sonradan eklendi:** ölçümün kendisinin doğru olduğu gösterilmiş.
Bu proje boyunca dört ayrı sessiz hata metrikleri bozdu (bölme sızıntısı,
görülmüş kareyle karşılaştırma, karar verilmemiş karenin negatif sayılması,
değerlendirmede tanınmayan sınıfın doğru sayılması). Hiçbiri hata mesajı
üretmedi. Model eğitmek kolay kısımdı; sayıların yalan söylememesini sağlamak
işin büyük bölümünü aldı ve gösterilmeye değer olan da o.

**Bu projede mAP anlamlı** — ilk projede olmadığı için değil, burada gerçekten
model eğitildiği için. Metriğin uygun olup olmadığı projeye göre değişir ve iki
proje bunun iki tarafını gösteriyor.

---

## 8. Riskler

| Risk | Etki | Önlem |
|---|---|---|
| Etiketleme sıkıcı, yarıda bırakılır | **En yüksek** | Aşamalara bölmek; her aşamada elde çalışan bir şey olması |
| Sınıf dağılımı çok dengesiz çıkar | Yüksek | Asgari eşik kuralı baştan tanımlı; "diğer" sınıfı var |
| İşaretler karede çok küçük | Orta | 4K kaynak kullanmak; tespit için yüksek çözünürlükte kırpma |
| Ticari tabelalar yanlış tespit üretir | Orta | Negatif örnek olarak etiketlemek |
| Kapsamın genişlemesi | Yüksek | Kapsam dışı listesine sadık kalmak |

İlk projenin dersi: en gerçekçi tehdit teknik değil, **bitirememek**. Orada
haftalık çalışan çıktı kuralı işe yaradı; burada da aynı kural geçerli.

---

*Bu rapor kapsamı sabitlemek için yazıldı. Sapmalar gerekçesiyle
`docs/proje-gunlugu.md`'ye kaydedilecek.*

---

## Ek — Aşama 1 başladı, ilk yaklaşım çöktü

**Tarih:** 19 Ağustos 2026

Kare seçiminde "işaret içerme olasılığına göre sırala" denendi: doygun
kırmızı/mavi, dairesel ya da üçgen, küçük bölgeleri saymak.

**Çalışmadı ve neden çalışmadığı projenin kendisi hakkında bir bulgu.**

Ölçüldü: yoğun şehir bölümünde taranan 200 karenin **196'sında** aday bulundu ve
kare başına **medyan 22 bölge** çıktı — gerçek işaret sayısı 1-3 iken. Önizlemeye
bakınca yakalananlar minare, dükkân tabelası, kırmızı kiosk ve bilbord
parçalarıydı; kadrajdaki tek gerçek trafik işareti ise **kaçırılmıştı**.

Sebep basit ve ön raporda zaten tahmin edilmişti: Türkiye şehir kadrajında
ticari tabelalar trafik işaretiyle **aynı renk ve şekil istatistiğini**
paylaşıyor. Renk ve şekil bunları ayıramaz — ayırabilseydi zaten bu projeye
gerek kalmazdı.

### Hazır model kullanılmadı

Hugging Face'te trafik işareti dedektörleri var ama indirme sayıları sıfıra
yakın ve hepsi Alman, Danimarka ya da Belarus veri setleriyle eğitilmiş.
Doğrulanmamış, başka ülkenin işaretlerini öğrenmiş bir modele bağlanmak veri
setine o modelin körlüklerini miras bırakırdı.

### Karar: kendi verimizle önyükleme

```
1. 150 kare düzgün zamansal örneklemeyle çıkarıldı  ← yapıldı
2. İlk parti elle etiketlenecek (~150 kutu)
3. O partiyle küçük bir sınıftan bağımsız dedektör eğitilecek
4. Sonraki kareler o modelle ön-işaretlenip insan düzeltecek
5. Düzeltilen veriyle model yeniden eğitilecek
```

Sıfırdan kutu çizmek yerine öneri düzeltmek belirgin daha hızlı; 5 saatlik
bütçe bu sayede 700'den fazla kutuya yetebilir. Model kendi verimizden
öğreneceği için dış bağımlılık da yok.

**Çıkarılan tohum küme:** 150 kare — 70 kuru gündüz, 40 yağmur, 40 gece.
Üç koşulun da baştan dahil olması önemli: ilk projede gece ve yağmur en sona
kalmıştı ve en değerli bulgular oradan çıktı.
