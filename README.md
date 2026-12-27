# Şifreli Trafikte Uygulama ve Saldırı Sınıflandırması

Şifreli (TLS) ağ trafiğinde, paket içeriği çözülmeden yalnızca **akış
istatistikleri** (paket boyları, varış zaman aralıkları, TCP bayrakları,
pencere boyutu) kullanılarak yapılan sınıflandırma çalışması.

İki veri seti, beş görev:

| Veri seti | Görev | Sınıf sayısı |
|---|---|---|
| CIC-Darknet2020 | Anonimleştirme (Tor/VPN vs doğrudan) | 2 |
| CIC-Darknet2020 | Trafik türü | 4 |
| CIC-Darknet2020 | Uygulama ailesi | 8 |
| CIC-IDS2017 | Saldırı tespiti (BENIGN vs ATTACK) | 2 |
| CIC-IDS2017 | Saldırı ailesi | 8 |

Bu veri setlerinde yüksek skor almak kolaydır: akış kimliği ve IP/port
sütunları sınıfla neredeyse birebir koreledir. Bu nedenle çalışmanın odağı
modelden çok **ölçümün kendisidir** — sızıntı temizliği, grup bazlı bölme ve
ablation deneyleriyle skorun ne anlama geldiği gösterilir.

## Sonuçlar (test kümesi, macro-F1)

| Görev | Lojistik Reg. | Random Forest | 1D-CNN |
|---|---|---|---|
| Darknet2020 — anonimleştirme | 0,805 | **0,956** | 0,920 |
| Darknet2020 — trafik türü | 0,647 | **0,909** | 0,778 |
| Darknet2020 — uygulama | 0,513 | **0,731** | 0,619 |
| IDS2017 — saldırı (ikili) | 0,952 | **0,995** | 0,985 |
| IDS2017 — saldırı ailesi | 0,769 | **0,949** | 0,788 |

Ek bulgular:

- **Zamanlama** en belirleyici özellik grubu (IAT, idle süreleri), **TCP
  bayrakları** en zayıfı.
- TLS alt kümesinde anonimleştirme tespiti bozulmuyor (0,962); uygulama ayrımı
  0,661'e düşüyor.
- 1D-CNN, uygulama görevinde Random Forest'ın gerisinde kalmaktadır; teşhis
  deneyi bunun konvolüsyonel mimariden değil, sırasız tablo verisinde derin
  öğrenmenin genel sınırından kaynaklandığını göstermektedir (MLP 0,617).
- **ONNX** dönüşümü kayıpsız: 304 KB → 20 KB, tek örnek gecikmesi 0,86 → 0,26 ms.

Ayrıntılı sonuçlar: `reports/RAPOR.pdf`.

## Veri setleri

**CIC-Darknet2020** — Canadian Institute for Cybersecurity (UNB).
ISCXTor2016 ve ISCXVPN2016 birleşimi; CICFlowMeter ile çıkarılmış 85 akış
özelliği, 158.616 akış.

**CIC-IDS2017** — aynı kurumun saldırı veri seti. 2.827.677 akış, 15 ham
saldırı etiketi (DDoS, DoS, BruteForce, PortScan, WebAttack, Botnet,
Infiltration). Darknet2020'de klasik saldırı sınıfları bulunmadığı için eklendi.

Kullanılan kaynaklar, doğrulama ve lisans notları: `docs/DATA.md`.

## Yöntem

### Sızıntı önlemleri

| Sütun | Neden çıkarıldı |
|---|---|
| `Flow ID` | Akışın 5-tuple kimliği; sınıfla birebir korele |
| `Src IP`, `Dst IP` | Cihaz/hedef kimliği — model IP ezberler |
| `Timestamp` | Zamansal sızıntı |
| `Src Port` | Efemeral; akış başına neredeyse benzersiz |
| `Dst Port` | Uygulama için doğrudan ipucu; ana deneyde dışarıda |

### Temizlik ve bölme

| Aşama | Darknet2020 | IDS2017 |
|---|---|---|
| Ham | 158.616 | 2.827.677 |
| Kopya sonrası | 119.577 | 2.233.299 |
| Eksik/sonsuz sonrası | 119.527 | — |
| Özellik | 62 | 69 |

- Birebir kopya tanımında kimlik/zaman sütunları karşılaştırma dışında kalır.
- Darknet2020 bölmesi `StratifiedGroupKFold`, grup = `Flow ID`: aynı 5-tuple'ın
  tüm kayıtları tek tarafta; train ∩ test = 0.
- IDS2017 bölmesi stratified %70/15/15; sınıf başına en çok 40.000 örnek.

### Ön işleme

1. İşaretli log: `sign(x) · log1p(|x|)`
2. `RobustScaler` — yalnızca eğitim kümesine fit
3. Sınıf ağırlığı: `balanced`

### 1D-CNN

```
girdi (n_features,) → (n_features, 1)
Conv1D(1→64, k=3) → BN → ReLU
Conv1D(64→128, k=3) → BN → ReLU → MaxPool(2)
Conv1D(128→128, k=3) → BN → ReLU
GlobalAvgPool → Dropout(0.3) → Linear(128 → sınıf)
```

Adam (lr=1e-3, wd=1e-4), batch 256, early stopping (patience 8, val macro-F1).

### Dağıtım

Üç görevin 1D-CNN modeli ONNX'e dönüştürülür; `onnxruntime` ile PyTorch
bağımlılığı olmadan çalışır.

## Ortam

| | |
|---|---|
| Python | 3.12 |
| Derin öğrenme | PyTorch 2.15 (CPU) |
| Makine öğrenmesi | scikit-learn 1.9 |
| Veri | pandas 3.1, numpy 2.5, fastparquet |
| Dağıtım | onnx, onnxruntime |
| Görselleştirme | matplotlib, seaborn |

GPU gerekmez; tüm eğitim CPU'da tamamlanır.

## Yapı

```
src/
  common.py               ortak sabitler (etiketler, sızıntı sütunları, TLS portları)
  01_eda.py               keşifsel analiz + grafikler
  02a_dup_probe.py        kopya stratejisi karşılaştırması
  02b_group_probe.py      Flow ID grup sızıntısı ölçümü
  03_prepare.py           temizlik + train/val/test bölme
  04_train.py             ön işleme + LR / RF / 1D-CNN
  05_ablation.py          port, TLS alt kümesi, özellik grubu ablation
  06_report_figs.py       özet grafikler ve tablo
  07_diagnosis.py         H1/H2/H3 teşhis deneyi
  08_make_docx.py         Markdown → Word
  09_finalize_report.py   Word → PDF
  10_onnx_export.py       ONNX export, doğrulama, gecikme ölçümü
  11_ids2017_attack.py    CIC-IDS2017 saldırı sınıflandırması
data/                     ham veri (repoda yok)
reports/                  RAPOR.pdf
results/                  metrikler, deney çıktıları
figures/                  grafikler
```

## Veri lisansı ve atıf

Veri dosyaları telif nedeniyle depoda tutulmaz; `docs/DATA.md` indirme
kaynaklarını ve doğrulama adımlarını içerir. Kullanımda aşağıdaki çalışmalara
atıf zorunludur:

> A. Habibi Lashkari, G. Kaur, A. Rahali, "DIDarknet: A Contemporary Approach
> to Detect and Characterize the Darknet Traffic using Deep Image Learning",
> 10th International Conference on Communication and Network Security, Tokyo, 2020.

> I. Sharafaldin, A. Habibi Lashkari, A. A. Ghorbani, "Toward Generating a New
> Intrusion Detection Dataset and Intrusion Traffic Characterization", 4th
> International Conference on Information Systems Security and Privacy (ICISSP), 2018.

## Lisans

Kod: MIT. Veri setleri: UNB CIC lisansı (atıfla yeniden dağıtım serbest).
