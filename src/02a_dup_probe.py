"""Kopya (duplicate) stratejisi karsilastirmasi.

Soru: hangi sutunlar uzerinden kopya sayacagiz?
Secim, hem ornek sayisini hem de sinif dagilimini etkiler.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from common import APP_COL, TRAFFIC_COL, load_raw, normalize_app

pd.set_option("display.width", 140)


def main() -> None:
    df = load_raw()
    df["app"] = normalize_app(df[APP_COL])

    base = len(df)
    print(f"ham satir: {base:,}\n")

    strategies = {
        "A. tum sutunlar": None,
        "B. Flow ID haric": ["Flow ID"],
        "C. Flow ID + Timestamp haric": ["Flow ID", "Timestamp"],
        "D. Flow ID + Timestamp + IP'ler haric": ["Flow ID", "Timestamp", "Src IP", "Dst IP"],
        "E. model girdisi (ID'ler + Timestamp haric)":
            ["Flow ID", "Timestamp", "Src IP", "Dst IP", "Src Port"],
    }

    rows = []
    for name, drop in strategies.items():
        sub = df.drop(columns=drop) if drop else df
        dup = sub.duplicated()
        n_dup = int(dup.sum())
        kept = df.loc[~dup]
        dist = kept["app"].value_counts()
        rows.append({
            "strateji": name,
            "kopya": n_dup,
            "kalan": len(kept),
            "kayip_%": round(n_dup / base * 100, 2),
            "en_buyuk_sinif_%": round(dist.iloc[0] / len(kept) * 100, 2),
            "Tor": int((kept[TRAFFIC_COL] == "Tor").sum()),
        })

    out = pd.DataFrame(rows)
    print(out.to_string(index=False))

    # Kopyalar hangi siniflarda yogunlasiyor?
    print("\n-- kopya satirlarin uygulama dagilimi (D stratejisi) --")
    sub = df.drop(columns=["Flow ID", "Timestamp", "Src IP", "Dst IP"])
    dupmask = sub.duplicated(keep="first")
    print(df.loc[dupmask, "app"].value_counts().to_string())
    print("\n-- ayni, tum veriye oranla --")
    ratio = (df.loc[dupmask, "app"].value_counts()
             / df["app"].value_counts()).dropna().sort_values(ascending=False)
    for k, v in ratio.items():
        print(f"  {k:<18} kopya orani %{v * 100:5.2f}")

    # Kopyalar belirli bir zamanda mi? (ayni akis iki kez mi yazilmis)
    print("\n-- kopya satirlarda Flow ID benzersizligi --")
    print(f"  kopya satir sayisi            : {n_dup:,}")
    print(f"  bunlarin Flow ID benzersizligi : {df.loc[dupmask, 'Flow ID'].nunique():,}")
    print("\n  Flow ID sutunu IP-port-IP-port-protokol kalibi tasiyor;")
    print("  yani benzersizligi akisin 5-tuples'ina esit. Kopya satirlarin")
    print("  Flow ID'si de tekrarlaniyorsa, ayni akis birden fazla satirda.")


if __name__ == "__main__":
    sys.exit(main())
