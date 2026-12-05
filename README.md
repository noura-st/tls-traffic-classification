# TLS Trafik Sınıflandırma — CIC-Darknet2020 + 1D-CNN

Şifreli (TLS) ağ trafiğinde, paket içeriği çözülmeden yalnızca **akış istatistikleri**
(paket boyları, varış zaman aralıkları, bayrak sayıları) kullanılarak

1. **uygulama ailesi** (8 sınıf) ve
2. **anonimleştirme durumu** (Tor/VPN vs doğrudan)

sınıflandırması yapan bir 1D-CNN modeli.

Ağ ve Bilgi Güvenliği dersi haftalık ödevi.

## Veri seti

**CIC-Darknet2020** — Canadian Institute for Cybersecurity (UNB).
ISCXTor2016 ve ISCXVPN2016 veri setlerinin birleşimi; CICFlowMeter ile
çıkarılmış 85 akış özelliği ve iki etiket katmanı.

Atıf:

> A. Habibi Lashkari, G. Kaur, A. Rahali, "DIDarknet: A Contemporary Approach to
> Detect and Characterize the Darknet Traffic using Deep Image Learning",
> 10th International Conference on Communication and Network Security, Tokyo, 2020.

Veri dosyası telif nedeniyle depoda tutulmaz. `data/Darknet.csv` olarak indirilmelidir
(kaynak: UNB CIC — sunucu kapalıyken GitHub aynası kullanıldı, bkz. `docs/DATA.md`).

## Ortam

| | |
|---|---|
| Python | 3.12 |
| Derin öğrenme | PyTorch 2.15 (CPU) |
| Makine öğrenmesi | scikit-learn 1.9 |
| Veri | pandas 3.1, numpy 2.5, fastparquet |
| Görselleştirme | matplotlib, seaborn |

GPU gerekmez; veri seti CPU'da dakikalar içinde eğitilir.

## Yapı

```
src/
  common.py           ortak sabitler (etiketler, sızıntı sütunları, TLS portları)
  01_eda.py           keşifsel analiz + grafikler
  02a_dup_probe.py    kopya stratejisi karşılaştırması
  02b_group_probe.py  Flow ID grup sızıntısı ölçümü
  03_prepare.py       temizlik + train/val/test bölme
  04_train.py         ön işleme + LR / RF / 1D-CNN eğitimi
  05_ablation.py      port ablation, TLS alt kümesi, özellik grubu ablation
data/
  Darknet.csv         ham veri (repoda yok)
  clean.parquet       temizlenmiş veri
  splits/             train / val / test
results/              metrik tabloları, raporlar, modeller
figures/              grafikler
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

## Sonuçlar

`results/` altında. Özet tablo: `results/04_metrics.csv`.

## Sınırlılıklar

- Veri setinde **klasik saldırı sınıfları yok** (DDoS, brute force vb.). "Saldırı"
  ekseni, veri setinin kendi güvenlik etiketiyle kurulmuştur: anonimleştirme
  (Tor/VPN) = şüpheli, doğrudan = benign. Raporda bu açıkça belirtilir.
- Verinin yalnızca **%12,9'u** TLS portlarındadır; "şifreli trafik" iddiası ayrı
  bir alt küme deneyiyle desteklenir.
- TLS alt kümesi deneyi train'de görülmüş akışları da içerir; tam genelleme testi
  değil, görev zorluğu ölçüsüdür.
- CIC-Darknet2020 tek bir laboratuvar ortamında, 2015-2016'da toplanmıştır;
  sonuçların güncel gerçek trafiğe taşınabilirliği sınanmamıştır.

## Lisans

Kod: MIT. Veri: UNB CIC lisansı (atıfla yeniden dağıtım serbest).
