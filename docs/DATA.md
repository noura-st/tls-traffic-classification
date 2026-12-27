# Veri seti notları

Bu çalışmada iki kamuya açık veri seti kullanılmıştır. Ham dosyalar
`.gitignore` kapsamındadır (telif ve boyut nedeniyle depoda tutulmaz);
aşağıdaki kaynaklardan indirildikten sonra `src/` altındaki betiklerle
yeniden üretilebilirler.

## 1. CIC-Darknet2020

**Kaynak:** Canadian Institute for Cybersecurity (UNB).
Resmi sayfa: https://www.unb.ca/cic/datasets/darknet2020.html

- Ham dosya: `Darknet.CSV` — 73,3 MB, 85 sütun, 158.616 satır
- Beklenen konum: `data/Darknet.csv`

### Edinme

Proje yürütülürken resmi indirme sunucusu bakım nedeniyle kapalıydı. Dosyanın
birebir kopyası kamuya açık bir GitHub deposundan alınmıştır. Bütünlük
aşağıdaki kontrollerle doğrulanmıştır:

| Kontrol | Beklenen (yayın) | İndirilen |
|---|---|---|
| Satır × sütun | 158.616 × 85 | 158.616 × 85 |
| Son iki sütun | `Label`, `Label.1` | aynı |
| Non-Tor | 110.442 | 110.442 |
| NonVPN | 23.863 | 23.863 |
| VPN | 22.919 | 22.919 |
| Tor | 1.392 | 1.392 |
| MD5 | — | `14ddd66fd7915b1262a45de66a9f3842` |

### Bilinen veri kalitesi sorunları

1. **Uygulama etiketi yazım tutarsızlığı** — `AUDIO-STREAMING` (1.520),
   `Video-streaming` (281), `File-transfer` (84) aynı sınıfların farklı yazımları.
   `src/common.py` içindeki `APP_CANON` ile normalize edilir.
2. **Birebir kopya akışlar** — 39.039 satır (%24,6). P2P akışlarının %50'si,
   Browsing'in %29,6'sı tekrar.
3. **Aynı 5-tuple'ın çoklu kaydı** — temizlik sonrası satırların %54'ü başka
   satırlarla aynı `Flow ID`'yi paylaşır (en kalabalık grup 438 satır).
   Rastgele train/test bölmesi sızıntıya yol açar.
4. **Sıfır süreli akışlar** — 52 satırda `Flow Bytes/s` veya `Flow Packets/s`
   sonsuz/eksik.
5. **Ölü sütunlar** — `Active Mean/Std/Max/Min` tamamen sıfır; CICFlowMeter bu
   sürümde aktif/idle segmentasyonunu hesaplamamış.
6. **TLS oranı düşük** — akışların yalnızca %12,9'u TLS portlarında.

## 2. CIC-IDS2017

**Kaynak:** Canadian Institute for Cybersecurity (UNB).
Resmi sayfa: https://www.unb.ca/cic/datasets/ids-2017.html

- Beklenen konum: `data/ids2017/CICIDS_Flow.parquet`
- İçerik: 2.827.677 akış, 84 sütun, 15 ham saldırı etiketi
- Özellikler CICFlowMeter ile aynı şemadadır (CIC-Darknet2020 ile ortak hat).

### Edinme

Hazır akış özellikleri parquet biçiminde:

```
https://huggingface.co/datasets/rdpahalavan/CIC-IDS2017
  └── Network-Flows/CICIDS_Flow.parquet
```

### Etiket dağılımı (ham)

| Etiket | Akış |
|---|---|
| BENIGN | 2.271.122 |
| DoS Hulk | 230.123 |
| PortScan | 158.804 |
| DDoS | 128.025 |
| DoS GoldenEye | 10.293 |
| FTP-Patator | 7.935 |
| SSH-Patator | 5.897 |
| DoS slowloris | 5.796 |
| DoS Slowhttptest | 5.499 |
| Bot | 1.956 |
| Web Attack – Brute Force | 1.507 |
| Web Attack – XSS | 652 |
| Infiltration | 36 |
| Web Attack – Sql Injection | 21 |
| Heartbleed | 11 |

`src/11_ids2017_attack.py` bu etiketleri 8 aileye indirger: BENIGN, DDoS, DoS,
BruteForce, PortScan, WebAttack, Botnet, Infiltration.

### Bilinen veri kalitesi sorunları

- 594.378 birebir kopya satır (%21); en çok PortScan (%43) ve BruteForce
  (%34) sınıflarında.
- Infiltration yalnızca 36 kayıt içerir; bu sınıf istatistiksel olarak güvenilir
  değildir.
- `protocol` sütunu metin (`tcp`/`udp`/`other`), sayısal değil.

## Lisans ve atıf

Her iki veri seti de UNB CIC tarafından yayımlanmıştır; atıfla yeniden dağıtım
serbesttir. Kullanımda aşağıdaki çalışmalara atıf zorunludur:

> A. Habibi Lashkari, G. Kaur, A. Rahali, "DIDarknet: A Contemporary Approach to
> Detect and Characterize the Darknet Traffic using Deep Image Learning",
> 10th International Conference on Communication and Network Security, Tokyo, 2020.

> I. Sharafaldin, A. Habibi Lashkari, A. A. Ghorbani, "Toward Generating a New
> Intrusion Detection Dataset and Intrusion Traffic Characterization", 4th
> International Conference on Information Systems Security and Privacy (ICISSP), 2018.
