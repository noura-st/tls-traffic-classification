"""02b - Grup sizintisi kontrolu.

Ayni 5-tuple (Flow ID) birden fazla satirda gorunuyorsa, rastgele
train/test bolmesi ayni akisin turevlerini iki tarafa dagitir.
Bu, skoru sisirir. Once olcelim, sonra grup-bazli bolme kuralim.
"""

from __future__ import annotations

import sys

import pandas as pd

from common import APP_COL, TRAFFIC_COL, load_raw, normalize_app


def main() -> None:
    df = load_raw()
    df["app"] = normalize_app(df[APP_COL])

    # Temizlik: kimlik + zaman + IP sutunlari cikarilip kopyalar atilir
    drop = ["Flow ID", "Timestamp", "Src IP", "Dst IP"]
    dedup = df.drop(columns=drop).drop_duplicates()
    # Flow ID'yi tekrar ekle (grup kimligi olarak lazim)
    dedup = dedup.join(df.loc[dedup.index, "Flow ID"])

    print(f"kopya temizligi sonrasi: {len(dedup):,} satir")

    vc = dedup["Flow ID"].value_counts()
    print(f"benzersiz Flow ID      : {vc.size:,}")
    print(f"birden fazla satirda   : {(vc > 1).sum():,}  "
          f"({(vc > 1).sum() / vc.size * 100:.2f} %)")
    print(f"bu satirlarin toplami  : {int(vc[vc > 1].sum()):,}  "
          f"({vc[vc > 1].sum() / len(dedup) * 100:.2f} %)")
    print(f"en kalabalik Flow ID   : {vc.iloc[0]:,} satir")

    print("\n-- en kalabalik 5 Flow ID --")
    for fid, n in vc.head().items():
        sub = dedup[dedup["Flow ID"] == fid]
        apps = sub["app"].unique()
        trav = sub[TRAFFIC_COL].unique()
        print(f"  {n:>4} satir | app={list(apps)[:3]} | trafik={list(trav)[:3]}")
        print(f"        {fid}")

    # Ayni Flow ID farkli sinifa dusuyor mu? (etiket tutarsizligi)
    print("\n-- ayni Flow ID icinde birden fazla uygulama etiketi --")
    mixed = dedup.groupby("Flow ID")["app"].nunique()
    print(f"  {int((mixed > 1).sum()):,} grup karisik")

    print("\n-- ayni Flow ID icinde birden fazla trafik etiketi --")
    mixed2 = dedup.groupby("Flow ID")[TRAFFIC_COL].nunique()
    print(f"  {int((mixed2 > 1).sum()):,} grup karisik")

    print("\nSONUC: Rastgele satir bolmesi yerine Flow ID bazli grup bolmesi")
    print("kullanilacak. Boylece ayni 5-tuple'in tum satirlari tek tarafta kalir.")


if __name__ == "__main__":
    sys.exit(main())
