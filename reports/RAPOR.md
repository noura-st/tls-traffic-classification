# Şifreli (TLS) Trafikte Uygulama ve Anonimleştirme Sınıflandırması: 1D-CNN Yaklaşımı

**Ders:** Ağ ve Bilgi Güvenliği — Haftalık Ödev

**Öğrenci:** Nur Satılmış

**Veri seti:** CIC-Darknet2020

**Model:** 1D-CNN (PyTorch)

**Kod:** https://github.com/noura-st/tls-traffic-classification

---

## İçindekiler

1. [Giriş](#1-giriş)
2. [İlgili Çalışmalar](#2-i̇lgili-çalışmalar)
3. [Materyal ve Yöntem](#3-materyal-ve-yöntem)
4. [Deneysel Sonuçlar](#4-deneysel-sonuçlar)
5. [Tartışma](#5-tartışma)
6. [Sonuç](#6-sonuç)
7. [Kaynaklar](#kaynaklar)
8. [Ek: Yeniden üretim](#ek-yeniden-üretim)

---

## Öz

Şifreleme (TLS), ağ trafiğinin içeriğini hem kullanıcı gizliliği hem de kötü niyetli
faaliyetler için görünmez kılar. Klasik imza tabanlı saldırı tespit sistemleri (IDS)
payload'a baktığı için TLS karşısında etkisizleşir. Bu çalışmada, paket içeriği
çözülmeden yalnızca **akış düzeyi istatistiklerden** (paket boyları, varış zaman
aralıkları, TCP bayrakları, pencere boyutları) yararlanarak iki sınıflandırma görevi
ele alınmıştır: (i) uygulama ailesinin 8 sınıfa ayrılması, (ii) trafiğin
anonimleştirilmiş (Tor/VPN) olup olmadığının belirlenmesi. CIC-Darknet2020 veri
seti üzerinde 1D-CNN, Random Forest ve lojistik regresyon karşılaştırılmıştır.
Sızıntı riski taşıyan kimlik sütunları çıkarılmış, birebir kopya akışlar ayıklanmış
ve train/test ayrımı Flow ID bazlı grup bölmesiyle yapılmıştır. Sonuçlar, şifreli
trafikte uygulama ayrımının anonimleştirme tespitinden belirgin biçimde zor
olduğunu göstermektedir. Anonimleştirme tespitinde Random Forest 0,956 macro-F1
değerine ulaşırken uygulama ayrımında 0,731'de kalmaktadır. 1D-CNN her iki görevi
de çözmekle birlikte tablo temsilinde ağaç modelinin gerisindedir; teşhis deneyi
bu farkın konvolüsyonel mimariden değil, sırasız istatistik vektöründe derin
öğrenmenin genel sınırından kaynaklandığını göstermektedir.

**Anahtar kelimeler:** şifreli trafik sınıflandırma, TLS, 1D-CNN, CIC-Darknet2020,
saldırı tespit sistemleri, akış istatistikleri

---

## 1. Giriş

TLS, web trafiğinin büyük bölümünü şifreler. Bu, kullanıcı mahremiyeti açısından
olumlu olsa da ağ yöneticisinin görünürlüğünü azaltır. Bir IDS/IPS, şifreli bir
akışın hangi uygulamaya ait olduğunu ve anonimleştirme (Tor/VPN) kullanıp
kullanmadığını bilemediğinde hem politika uygulayamaz hem de şüpheli davranışı
ayırt edemez.

Bu ödevde cevaplanan soru: **paket içeriğine erişmeden, yalnızca akış
istatistikleriyle TLS trafiği sınıflandırılabilir mi?** İkincil soru: bu tür bir
modelde hangi özellik grupları belirleyicidir?

Katkılar:

1. CIC-Darknet2020 üzerinde sızıntısız bir değerlendirme protokolü (kimlik
   sütunlarının çıkarılması, kopya ayıklama, Flow ID bazlı grup bölmesi).
2. 1D-CNN ile klasik baseline'ların karşılaştırılması.
3. Port numarası ve özellik grubu ablation'ları ile modelin neye dayandığının
   gösterilmesi.
4. TLS alt kümesi üzerinde ayrı değerlendirme.

---

## 2. İlgili Çalışmalar

*(Bu bölüm haftalık ödev kapsamında kısa tutulmuştur; bitirme raporunda
genişletilecektir.)*

CIC-Darknet2020, Tor ve VPN trafiğini birleştiren iki katmanlı etiket yapısıyla
Habibi Lashkari ve ark. tarafından yayımlanmıştır [1]. Veri seti CICFlowMeter ile
çıkarılan 85 akış özelliği içerir. Literatürde aynı veri seti üzerinde karar
ağacı, lojistik regresyon, rastgele orman ve CNN tabanlı yaklaşımlar
denenmiştir [2], [3].

Şifreli trafik sınıflandırmasında iki yaklaşım öne çıkar: (i) paket boyu ve
zamanlama dizilerinden öğrenen derin modeller, (ii) akış düzeyi istatistiklerle
çalışan tablo modelleri. Bu çalışma ikinci gruba girer; avantajı, modelin
gerçek zamanlı bir IDS'e düşük maliyetle takılabilmesidir.

---

## 3. Materyal ve Yöntem

### 3.1 Veri seti

CIC-Darknet2020 [1]: 158.616 akış, 85 sütun, iki etiket katmanı.

| Katman | Sınıflar |
|---|---|
| Trafik türü | Non-Tor (110.442), NonVPN (23.863), VPN (22.919), Tor (1.392) |
| Uygulama | Browsing, Chat, Email, File-Transfer, P2P, Audio-Streaming, Video-Streaming, VOIP |

Veri kaynağı: UNB CIC resmi sayfası [1]. Proje yürütülürken resmi indirme
sunucusu bakımda olduğu için birebir aynı dosyanın GitHub aynası kullanılmıştır.
Bütünlük; satır/sütun sayısı, etiket dağılımı ve MD5 (`14ddd66f…`) ile
doğrulanmıştır (bkz. `docs/DATA.md`).

Etiket dağılımı Şekil 1'de verilmiştir. Tor sınıfı verinin yalnızca %0,88'idir;
bu nedenle değerlendirmede accuracy yerine macro-F1 ve MCC kullanılmıştır.

![Şekil 1](../figures/01_label_distribution.png)

*Şekil 1 — CIC-Darknet2020 etiket dağılımı (sol: trafik türü, sağ: normalize
edilmiş uygulama sınıfları).*

### 3.2 Veri temizliği

| İşlem | Sonuç |
|---|---|
| Ham | 158.616 |
| Birebir kopya ayıklama | 119.577 |
| Eksik/sonsuz değer | 119.527 |
| Sabit sütun | 15 sütun atıldı |
| Etiket normalizasyonu | 11 yazım → 8 sınıf |

Kopya tanımında `Flow ID`, `Timestamp`, `Src IP`, `Dst IP` karşılaştırma dışında
bırakılmıştır; bunlar akışın kimliği, ölçüm değil. Sonuç sayısı (119.577),
literatürdeki bağımsız bir çalışmanın bildirdiği sayıyla birebir aynıdır [4].

Kopyalar sınıflara göre eşit dağılmamaktadır: P2P akışlarının %50,0'ı,
Browsing akışlarının %29,6'sı birebir tekrardır. Bu durum, kopya temizliği
yapılmadığında modelin özellikle bu iki sınıfta ezberleme eğilimine gireceğini
göstermektedir.

Atık sütunlar iki gruba ayrılır. (i) 15 sabit sütun (ör. `URG Flag Count`,
`CWE Flag Count`, `Active Mean/Std/Max/Min`) hiçbir akışta değişmediği için
bilgi taşımaz. (ii) `Flow Bytes/s` ve `Flow Packets/s` sütunlarında sıfır süreli
akışlar nedeniyle 52 sonsuz değer oluşmuş; bunlar NaN'a çevrilip ilgili 50 satır
atılmıştır.

### 3.3 Sızıntı önlemleri

Çıkarılan sütunlar: `Flow ID`, `Src IP`, `Dst IP`, `Timestamp`, `Src Port`.
`Dst Port` ana deneyde çıkarılmış, ablation'da etkisi ölçülmüştür.

Grup bölmesi: `StratifiedGroupKFold`, grup = `Flow ID`. Aynı 5-tuple'ın tüm
kayıtları tek tarafta kalır; "yeni bağlantı" senaryosu test edilir.

Bu karar kritiktir: temizlik sonrası satırların **%54'ü** başka satırlarla aynı
`Flow ID`'yi paylaşmaktadır ve en kalabalık grupta 438 kayıt bulunmaktadır.
CICFlowMeter uzun akışları zaman aşımıyla parçalara böldüğü için aynı bağlantı
çok sayıda kayda karşılık gelir. Rastgele bölme yapılsaydı bu parçalar hem
eğitime hem teste düşer ve skorlar iyimser biçimde şişerdi.

| Bölme | Satır | Oran | Grup |
|---|---|---|---|
| train | 85.375 | 71,4 % | 56.520 |
| val | 17.076 | 14,3 % | 11.304 |
| test | 17.076 | 14,3 % | 11.286 |

Grup kesişimi üç yönde de sıfırdır (train∩val = train∩test = val∩test = 0).

### 3.4 Ön işleme

1. İşaretli log dönüşümü: `sign(x)·log1p(|x|)`
2. `RobustScaler` (medyan/IQR), yalnızca train'e fit
3. Sınıf ağırlığı: `n/(k·n_c)`

### 3.5 Modeller

| Model | Yapılandırma |
|---|---|
| Lojistik Regresyon | max_iter=2000, balanced |
| Random Forest | 200 ağaç, min_samples_leaf=2, balanced_subsample |
| 1D-CNN | Conv1D(1→64)→Conv1D(64→128)→Pool→Conv1D(128→128)→GAP→Dropout(0.3)→Linear |

1D-CNN eğitimi: Adam (lr=1e-3, wd=1e-4), batch 256, early stopping
(patience=8, val macro-F1).

### 3.6 Değerlendirme

macro-F1 birincil ölçüt; ayrıca balanced accuracy, MCC, sınıf bazlı recall ve
karışıklık matrisi. Sınıf dengesizliği (Tor %1) nedeniyle accuracy tek başına
raporlanmamıştır.

---

## 4. Deneysel Sonuçlar

Sayılar `results/04_metrics.csv`, `results/05_ablation.csv` ve
`results/07_diagnosis.txt` dosyalarından okunmuştur.

### 4.1 Ana karşılaştırma (test, macro-F1)

| Model | Anonim (2 sınıf) | Trafik türü (4) | Uygulama (8) |
|---|---|---|---|
| Lojistik Regresyon | 0,805 | 0,647 | 0,513 |
| Random Forest | **0,956** | **0,909** | **0,731** |
| 1D-CNN | 0,920 | 0,778 | 0,619 |

![Şekil 2](../figures/06_model_comparison.png)

*Şekil 2 — Modellerin görev bazında test macro-F1 ve MCC değerleri.*

Tam metrik tablosu:

| Model | Görev | Accuracy | Balanced acc | macro-F1 | MCC |
|---|---|---|---|---|---|
| Lojistik Reg. | Anonim | 0,8535 | 0,8704 | 0,8047 | 0,6408 |
| Random Forest | Anonim | 0,9720 | 0,9557 | 0,9557 | 0,9114 |
| 1D-CNN | Anonim | 0,9485 | 0,9265 | 0,9198 | 0,8398 |
| Lojistik Reg. | Trafik türü | 0,8172 | 0,7333 | 0,6466 | 0,6944 |
| Random Forest | Trafik türü | 0,9714 | 0,8833 | 0,9092 | 0,9495 |
| 1D-CNN | Trafik türü | 0,9105 | 0,8032 | 0,7777 | 0,8459 |
| Lojistik Reg. | Uygulama | 0,6258 | 0,5378 | 0,5129 | 0,5521 |
| Random Forest | Uygulama | 0,8199 | 0,7358 | 0,7312 | 0,7825 |
| 1D-CNN | Uygulama | 0,7228 | 0,6405 | 0,6192 | 0,6710 |

**Temel bulgu:** Random Forest üç görevde de 1D-CNN'in önündedir. Bu, önerilen
yöntemin başarısız olduğu anlamına gelmez; tablo verisinde ağaç topluluklarının
temsil biçimiyle daha uyumlu olduğunu gösterir. Ayrıntılı teşhis Bölüm 4.5'tedir.

### 4.1.1 Sınıf bazlı analiz (uygulama görevi)

| Sınıf | RF F1 | 1D-CNN F1 | Fark | Test n |
|---|---|---|---|---|
| Audio-Streaming | 0,8541 | 0,7508 | −0,1033 | 2.904 |
| Browsing | 0,9021 | 0,8308 | −0,0712 | 4.673 |
| Chat | 0,6828 | 0,4959 | −0,1869 | 1.660 |
| Email | 0,5451 | 0,3055 | −0,2396 | 876 |
| File-Transfer | 0,7853 | 0,6306 | −0,1547 | 1.596 |
| P2P | 0,9465 | 0,9197 | −0,0268 | 3.466 |
| VOIP | 0,4360 | 0,3426 | −0,0934 | 510 |
| Video-Streaming | 0,6977 | 0,4354 | −0,2623 | 1.391 |

![Şekil 3](../figures/07_class_f1_rf_vs_cnn.png)

*Şekil 3 — Uygulama sınıflandırmasında sınıf bazlı F1: Random Forest ve 1D-CNN.*

CNN, uzun ve düzenli akışlarda (P2P) RF ile neredeyse eşittir; kısa ve seyrek
akışlarda (Email, Video-Streaming) belirgin biçimde geridedir.

Karışıklık matrisi, CNN'in **Video-Streaming'e yığılma** eğilimini göstermektedir:
Audio→Video 619, Browsing→Video 462, File-Transfer→Video 360, Chat→Video 107.
RF'de aynı hatalar sırasıyla 347, 91, 63 ve 0'dır. Buna karşılık CNN'in Video
recall'ı yüksektir (1.015/1.391); yani Video'yu buluyor ama komşu sınıfları da
ona çekiyor.

### 4.2 Port ablation

| Görev | Portsuz | Portlu | Fark |
|---|---|---|---|
| Uygulama | 0,7312 | 0,7392 | +0,0080 |
| Anonim | 0,9557 | 0,9555 | −0,0002 |
| Trafik türü | 0,9092 | 0,9112 | +0,0020 |

Tek başına `Dst Port`: uygulama F1 = 0,3231, anonim F1 = 0,6482.

![Şekil 4](../figures/05_port_ablation.png)

*Şekil 4 — Hedef portun modele dahil edilmesinin etkisi.*

**Yorum:** Port numarası beklendiği kadar büyük fark yaratmıyor; çünkü akış
istatistikleri port bilgisini zaten kısmen taşıyor. Yine de tek başına portun
anonimlik ayrımında 0,65 F1 vermesi, modelin port ezberleme eğilimini gösteriyor —
bu yüzden ana deneyden çıkarılması doğru karardır.

### 4.3 TLS alt kümesi

TLS portları (443, 465, 563, 636, 853, 989, 990, 992, 993, 994, 995, 8443,
9001, 9030) üzerinden tanımlanmıştır. Tüm veride 15.387 akış (%12,9); test
kümesinde 2.078 akış (%12,17).

| Görev | macro-F1 |
|---|---|
| Uygulama | 0,6613 |
| Anonim | 0,9622 |

**Yorum:** Anonimleştirme tespiti TLS alt kümesinde neredeyse hiç kayıp
yaşamıyor (0,9622). Uygulama ayrımı ise zorlaşıyor: VOIP recall = 0 (test
kümesinde tek örnek), P2P recall = 0,54. Bunun başlıca nedeni TLS alt kümesinde
sınıf dağılımının çok çarpık olması (VOIP=1, P2P=13).

### 4.4 Özellik grubu ablation

| Grup | Özellik | macro-F1 (uygulama) |
|---|---|---|
| Zamanlama | 18 | 0,6639 |
| Hacim | 13 | 0,6498 |
| Pencere | 11 | 0,6192 |
| Boyut | 14 | 0,5339 |
| Bayrak | 6 | 0,3025 |

![Şekil 5](../figures/05_group_ablation.png)

*Şekil 5 — Özellik gruplarının tek başına ayırt ediciliği (uygulama görevi).*

**Yorum:** Uygulama ayrımında en belirleyici grup **zamanlama** (IAT, idle).
Bu, şifreli trafikte uygulama davranışının öncelikle "ne zaman konuştuğu" ile
ayrıştığını gösteriyor. TCP bayrakları tek başına neredeyse işe yaramıyor.

### 4.5 1D-CNN neden Random Forest'ın gerisinde? (teşhis)

Üç hipotez sınandı.

**H1: Özellik sırasına bağımlılık.** 62 özelliğin sırası rastgele karıştırılıp
CNN yeniden eğitildi. Sonuç değişmedi:

| Model | Normal sıra | Karışık sıra | Fark |
|---|---|---|---|
| Random Forest | 0,7312 | 0,7303 | −0,0008 |
| 1D-CNN | 0,5889 | 0,5903 | +0,0014 |

CNN sıradan bağımsızdır (GlobalAvgPool nedeniyle). H1 **reddedildi**.

**H2: Yetersiz eğitim / hiperparametre.** Daha uzun eğitim ve farklı öğrenme
oranı denendi:

| Ayar | Val macro-F1 |
|---|---|
| 25 epoch, lr=1e-3 | 0,5964 |
| 25 epoch, lr=5e-4 | 0,5916 |
| 40 epoch, lr=1e-3 | 0,6135 |

Tavan 0,62 civarında. RF'nin 0,73'üne ulaşmıyor. H2 **reddedildi**.

**H3: Sorun konvolüsyon değil, derin öğrenmenin kendisi.** Aynı ön işleme ve
aynı veri üzerinde tam bağlı bir MLP eğitildi (62→256→128→8, dropout 0,3):

| Model | Uygulama macro-F1 |
|---|---|
| Random Forest (ağaç) | 0,7312 |
| 1D-CNN (konvolüsyon) | 0,6192 |
| MLP (tam bağlı) | 0,6166 |

MLP ve CNN neredeyse aynı yerde. Yani kayıp **konvolüsyona özgü değil**;
62 seyrek/tablo özelliği üzerinde sinir ağı eğitmenin genel sınırıdır. Ağaç
tabanlı modeller bu temsilde doğal olarak daha güçlüdür.

**Sonuç:** Önerilen 1D-CNN, görevi çözmektedir ancak bu veri setinde en iyi
model değildir. Rapor bunu gizlemek yerine temsil biçimi tartışmasına bağlar:
paket boyu **dizileri** (sequence) gibi gerçek sıralı veriyle çalışıldığında
konvolüsyonun avantajı ortaya çıkar; CICFlowMeter'ın ürettiği gibi sırasız
istatistik vektörlerinde ağaç modelleri öndedir.

### 4.6 En önemli özellikler

Random Forest Gini önemine göre ilk beş özellik: `Idle Max` (0,0621),
`Idle Min` (0,0493), `Idle Mean` (0,0447), `Flow IAT Max` (0,0437),
`Flow IAT Min` (0,0429). Hepsi zamanlama grubundan — 4.4 ile tutarlıdır.

![Şekil 6](../figures/05_feature_importance.png)

*Şekil 6 — Uygulama sınıflandırmasında en önemli 15 özellik (Gini önemi).*

---

## 5. Tartışma

**Şifreli trafikte sınıflandırma mümkün mü?** Evet, ama göreve bağlı.
Anonimleştirme tespiti (Tor/VPN vs doğrudan) akış istatistikleriyle yüksek
başarımla yapılabiliyor (RF 0,956). Uygulama ayrımı daha zor; TLS alt kümesinde
0,66'ya düşüyor.

**Hangi model seçilmeli?** Bu veri seti ve bu temsil biçimi için Random Forest
en güçlü seçenektir. 1D-CNN görevi çözmekte ancak ağaç modelinin gerisinde
kalmaktadır; teşhis, kaybın konvolüsyona değil, sırasız istatistik vektörü
üzerinde derin öğrenmenin genel sınırına bağlı olduğunu göstermiştir (MLP 0,617,
CNN 0,619). Bu nedenle 1D-CNN'in gerçek avantajı, ham paket boyu dizileri gibi
**sıralı** veriyle çalışıldığında ortaya çıkar.

**Gizlilik–görünürlük dengesi.** Bu sonuçlar, şifrelemenin içeriği gizlese de
davranışsal iz bıraktığını gösteriyor. Aynı teknik hem savunma (IDS) hem de
gözetim amaçlı kullanılabilir; bu ikili kullanım, şifreli trafik analizinin etik
boyutunu oluşturur.

**Sınırlılıklar.**

1. Veri setinde klasik saldırı sınıfları yok. "Saldırı" ekseni anonimleştirme
   üzerinden kurulmuştur; DDoS/brute-force gibi sınıflar için CIC-IDS2017 gibi
   ek veri seti gerekir.
2. TLS oranı düşük (%12,9).
3. TLS alt kümesi deneyi train'de görülmüş akışları içerir; tam genelleme testi
   değildir.
4. Veri 2015-2016'da toplanmıştır; güncel trafiğe taşınabilirlik sınanmamıştır.
5. Tek veri seti, tek bölme; sonuçların varyansı raporlanmamıştır (5-fold CV
   eklenebilir).

---

## 6. Sonuç

TLS trafiğinde, payload'a erişmeden yalnızca akış istatistikleriyle
anonimleştirme tespiti yüksek başarımla yapılabilmektedir (macro-F1 0,956).
Uygulama ailelerinin ayrımı ise özellikle TLS alt kümesinde zorlaşmaktadır
(0,66). Zamanlama tabanlı özellikler (IAT, idle süreleri) en belirleyici
gruptur; TCP bayrakları tek başına yetersizdir.

Yöntem karşılaştırmasında tablo temsili için Random Forest 1D-CNN'in önündedir.
Teşhis deneyi, bu farkın konvolüsyonel mimariden değil, sırasız istatistik
vektöründe derin öğrenmenin genel sınırından kaynaklandığını göstermiştir.

Gelecek çalışma: (i) CIC-IDS2017 ile gerçek saldırı sınıflarının eklenmesi,
(ii) ham paket boyu dizileri üzerinde çalışan sekans modelleriyle karşılaştırma,
(iii) 5-fold çapraz doğrulama ile varyans raporu, (iv) modelin gecikme ve bellek
maliyetinin ölçülmesi.

---

## Kaynaklar

[1] A. Habibi Lashkari, G. Kaur, A. Rahali, "DIDarknet: A Contemporary Approach
to Detect and Characterize the Darknet Traffic using Deep Image Learning,"
10th International Conference on Communication and Network Security, Tokyo, 2020.

[2] L. D'hooge, "CIC-Darknet2020," Kaggle, 2021.

[3] K. Fye vd., "CMUDarknet: ML techniques to detect darknet traffic,"
GitHub, 2021.

[4] Machine Learning for Heterogeneous Network Traffic Classification:
A Comparative Study Across Four Datasets, NTNU Open Journal, 2026.

[5] T. Fawcett, "An introduction to ROC analysis," Pattern Recognition
Letters, c. 27, s. 8, 861-874, 2006.

---

## Ek: Yeniden üretim

```powershell
python -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt

# data/Darknet.csv indir (kaynak: docs/DATA.md)

cd src
..\venv\Scripts\python.exe 01_eda.py          # kesifsel analiz + grafikler
..\venv\Scripts\python.exe 02a_dup_probe.py   # kopya stratejisi karsilastirmasi
..\venv\Scripts\python.exe 02b_group_probe.py # grup sizintisi olcumu
..\venv\Scripts\python.exe 03_prepare.py      # temizlik + bolme
..\venv\Scripts\python.exe 04_train.py        # LR / RF / 1D-CNN
..\venv\Scripts\python.exe 05_ablation.py     # port, TLS, ozellik grubu
..\venv\Scripts\python.exe 06_report_figs.py  # ozet grafikler
..\venv\Scripts\python.exe 07_diagnosis.py    # H1/H2/H3 teshisi
```

Rastgelelik sabittir (`seed = 42`). Eğitim CPU'da yaklaşık 40 dakika sürer.

### Donanım ve ortam

| | |
|---|---|
| CPU | Intel i7-1165G7, 4 çekirdek / 8 iş parçacığı |
| RAM | 16 GB |
| GPU | Yok (CPU eğitimi) |
| Python | 3.12.10 |
| PyTorch | 2.15.0+cpu |
| scikit-learn | 1.9.1 |

### Etik beyan

Çalışma yalnızca kamuya açık, anonimleştirilmiş bir akademik veri seti üzerinde
yürütülmüştür; canlı sistemlere veya insan verisine erişilmemiştir. Tüm deneysel
sonuçlar `src/` altındaki betiklerle yeniden üretilebilir.
