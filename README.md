# TLS Trafik Sınıflandırma — CIC-Darknet2020 + 1D-CNN

Şifreli ağ trafiğinde paket içeriği görünmez. Bu çalışma, içeriğe hiç bakmadan yalnızca
**akış istatistiklerinden** (paket boyları, varış zaman aralıkları, bayrak sayıları)
iki soruyu ayırt etmeye çalışıyor:

1. **Uygulama ailesi** — 8 sınıf
2. **Anonimleştirme durumu** — Tor/VPN üzerinden mi, doğrudan mı

Model 1D-CNN. Ama projenin asıl meselesi model değil, ölçümün kendisi: bu veri setinde
yüksek skor almak kolay, çünkü akış kimliği ve IP/port sütunları sınıfla neredeyse
birebir korele. Sızıntıyı temizlemeden elde edilen skor bir şey söylemiyor.

## Veri setleri

**CIC-Darknet2020** — Canadian Institute for Cybersecurity (UNB). ISCXTor2016 ve
ISCXVPN2016 birleşimi; CICFlowMeter ile çıkarılmış 85 akış özelliği, iki etiket katmanı.

**CIC-IDS2017** — saldırı tarafı için. 2.827.677 akış, 84 sütun, aynı CICFlowMeter
şeması. Darknet2020'de klasik saldırı sınıfları (DDoS, brute force, port tarama)
bulunmadığı için eklendi.

> A. Habibi Lashkari, G. Kaur, A. Rahali, "DIDarknet: A Contemporary Approach to
> Detect and Characterize the Darknet Traffic using Deep Image Learning",
> 10th International Conference on Communication and Network Security, Tokyo, 2020.

Veri dosyaları telif nedeniyle depoda tutulmaz; indirme adresleri `docs/DATA.md`
içinde.

## Ortam

| | |
|---|---|
| Python | 3.12 |
| Derin öğrenme | PyTorch 2.15 (CPU) |
| Makine öğrenmesi | scikit-learn 1.9 |
| Veri | pandas 3.1, numpy 2.5, fastparquet |
| Çıkarım | onnx, onnxruntime |
| Görselleştirme | matplotlib, seaborn |

GPU gerekmez; Darknet2020 CPU'da dakikalar içinde eğitilir.

## Yapı

```
src/
  common.py            ortak sabitler (etiketler, sızıntı sütunları, TLS portları)
  01_eda.py            keşifsel analiz + grafikler
  02a_dup_probe.py     kopya stratejisi karşılaştırması
  02b_group_probe.py   Flow ID grup sızıntısı ölçümü
  03_prepare.py        temizlik + train/val/test bölme
  04_train.py          ön işleme + LR / RF / 1D-CNN eğitimi
  05_ablation.py       port ablation, TLS alt kümesi, özellik grubu ablation
  06_report_figs.py    rapor grafikleri
  07_diagnosis.py      hata analizi
  10_onnx_export.py    ONNX export, sayısal doğrulama, gecikme ve boyut ölçümü
  11_ids2017_attack.py saldırı sınıflandırma (CIC-IDS2017)
data/                  ham veri (repoda yok), clean.parquet, splits/
results/               metrik tabloları, raporlar, modeller
figures/               grafikler
```

## Yöntem özeti

### Sızıntı önlemleri

| Sütun | Neden çıkarıldı |
|---|---|
| `Flow ID` | Akışın 5-tuple kimliği; sınıfla birebir korele |
| `Src IP`, `Dst IP` | Cihaz/hedef kimliği — model IP ezberler |
| `Timestamp` | Zamansal sızıntı |
| `Src Port` | Efemeral; akış başına neredeyse benzersiz |
| `Dst Port` | Uygulama için doğrudan ipucu; ana deneyde dışarıda, ablation'da gösterildi |

### Temizlik

| Aşama | Satır |
|---|---|
| Ham | 158.616 |
| Kopya sonrası | 119.577 |
| Eksik/sonsuz sonrası | 119.527 |

- 39.039 birebir kopya akış atıldı (%24,6)
- 15 sabit sütun atıldı
- 52 sonsuz değer NaN'a çevrilip 50 satır atıldı
- 3 yazım varyantı (`AUDIO-STREAMING`, `Video-streaming`, `File-transfer`) normalize edildi

### Bölme

`StratifiedGroupKFold`, grup = `Flow ID`. Aynı 5-tuple'ın tüm parçaları tek tarafta kalır.

| Bölme | Satır | Oran | Grup |
|---|---|---|---|
| train | 85.375 | 71,4 % | 56.520 |
| val | 17.076 | 14,3 % | 11.304 |
| test | 17.076 | 14,3 % | 11.286 |

Grup kesişimi: 0.

### Ön işleme

1. İşaretli log: `sign(x) · log1p(|x|)`
2. `RobustScaler`, **sadece train'e fit**
3. Sınıf ağırlığı: `balanced`

### 1D-CNN

```
girdi (62,) → (62,1)
Conv1D(1→64, k=3) → BN → ReLU
Conv1D(64→128, k=3) → BN → ReLU → MaxPool(2)
Conv1D(128→128, k=3) → BN → ReLU
GlobalAvgPool → Dropout(0.3) → Linear(128→sınıf)
```

Adam (lr=1e-3, wd=1e-4), batch 256, early stopping (patience 8, val macro-F1).

## Saldırı sınıflandırma (CIC-IDS2017)

Darknet2020'de saldırı sınıfı olmadığı için ikinci bir eksen eklendi. 15 ham etiket
7 aileye indirildi: `BENIGN`, `DDoS`, `DoS`, `BruteForce`, `PortScan`, `WebAttack`,
`Botnet`. İki hedef öğrenildi: ikili (saldırı / değil) ve 7 sınıflı aile.

İki farklı bölme raporlanır:

- **Rastgele stratifiye** — alışılmış yöntem, ama gerçek IDS koşulundan uzak
- **Zaman bazlı** — eğitim ilk günler, test son gün

İkinci bölme, modelin yeni gelen trafiğe ne kadar taşındığını gösterdiği için ayrı
sunulur. Aynı sızıntı sütunları burada da çıkarıldı.

## Çıkarım: ONNX

Bir IDS modeli gerçek ağda çalışacaksa hedef ortamda PyTorch kurulu olmayabilir.
`10_onnx_export.py` üç görevin modelini ONNX'e aktarır ve şunları ölçer:

1. ONNX çıktısı PyTorch ile sayısal olarak aynı mı (doğrulama)
2. Gecikme: batch=1 ve batch=256, PyTorch vs ONNX Runtime
3. Model boyutu
4. Dinamik int8 nicemleme sonrası boyut ve F1 kaybı

## Sonuçlar

`results/` altında. Özet tablo `results/04_metrics.csv`, ONNX ölçümleri
`results/10_onnx.csv`, saldırı deneyi `results/11_*`.

## Sınırlılıklar

- Darknet2020'de klasik saldırı sınıfları yok; o veri setindeki "şüpheli" ekseni
  anonimleştirme etiketiyle kurulmuştur (Tor/VPN = şüpheli, doğrudan = benign).
  Saldırı tarafı ayrı veri setiyle (IDS2017) ele alınmıştır.
- Verinin yalnızca **%12,9'u** TLS portlarındadır; "şifreli trafik" iddiası ayrı bir
  alt küme deneyiyle desteklenir.
- TLS alt kümesi deneyi train'de görülmüş akışları da içerir; tam genelleme testi
  değil, görev zorluğu ölçüsüdür.
- CIC-Darknet2020 tek bir laboratuvar ortamında, 2015-2016'da toplanmıştır;
  sonuçların güncel gerçek trafiğe taşınabilirliği sınanmamıştır.
- Nicemleme sonrası kayıp ölçülmüştür ancak model saha koşullarında uzun süre
  çalıştırılarak sınanmamıştır.

## Lisans

Kod: MIT. Veri: UNB CIC lisansı (atıfla yeniden dağıtım serbest).
