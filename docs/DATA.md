# Veri seti notları

## Kaynak

**CIC-Darknet2020** — Canadian Institute for Cybersecurity, University of New Brunswick.

- Resmi sayfa: https://www.unb.ca/cic/datasets/darknet2020.html
- Ham dosya: `Darknet.CSV` (73,3 MB, 85 sütun, 158.616 satır)

## İndirme sırasında karşılaşılan durum

Resmi indirme sunucusu (`205.174.165.80`) bu proje yürütülürken bakım nedeniyle
kapalıydı; tüm istekler `text/html` (98 KB) döndürdü. Kaggle kopyası API anahtarı
gerektiriyordu. Bu nedenle **birebir aynı dosyanın GitHub aynası** kullanıldı:

```
https://raw.githubusercontent.com/nidhibhagat987-hue/
  Darknet-Traffic-Classification-XAI/main/dataset/Darknet.csv
```

## Bütünlük doğrulaması

Aşağıdaki kontroller orijinal yayınla eşleşir:

| Kontrol | Beklenen (yayın) | İndirilen |
|---|---|---|
| Satır × sütun | 158.616 × 85 | 158.616 × 85 |
| Son iki sütun | `Label`, `Label.1` | aynı |
| Non-Tor | 110.442 | 110.442 |
| NonVPN | 23.863 | 23.863 |
| VPN | 22.919 | 22.919 |
| Tor | 1.392 | 1.392 |
| MD5 | — | `14ddd66fd7915b1262a45de66a9f3842` |

## Lisans

UNB CIC, veri setinin herhangi bir biçimde yeniden dağıtılmasına ve aynalanmasına
izin verir; ancak her kullanımda atıf zorunludur:

> A. Habibi Lashkari, G. Kaur, A. Rahali, "DIDarknet: A Contemporary Approach to
> Detect and Characterize the Darknet Traffic using Deep Image Learning",
> 10th International Conference on Communication and Network Security, Tokyo, 2020.

Bu nedenle ham CSV repoya eklenmemiştir (`.gitignore`). Yeniden üretmek için
yukarıdaki adresten `data/Darknet.csv` olarak indirip `src/03_prepare.py`
çalıştırmak yeterlidir.

## Bilinen veri kalitesi sorunları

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
