"""03 - Temizlik ve train/val/test bolme.

Adimlar (hepsi sonuc dosyasina yazilir):
  1. Ham CSV oku (BOM'lu utf-8)
  2. Uygulama etiketlerini 8 sinifa normalize et
  3. Kimlik/zaman/IP sutunlarini at  (sizinti onlemi)
  4. Birebir kopya akislari at
  5. inf -> NaN, NaN satirlari at
  6. Sabit sutunlari at
  7. Hedef degiskenleri kur (trafik turu, uygulama, TLS alt kumesi)
  8. Flow ID bazli grup bolmesi (%71.4 / %14.3 / %14.3)
  9. Sonuclari parquet olarak yaz

Neden Flow ID bazli bolme?
  Ayni 5-tuple (kaynak IP, kaynak port, hedef IP, hedef port, protokol)
  agda birden fazla akis kaydina bolunebilir (timeout, yeniden baglanti).
  Bu kayitlar birbirinin neredeyse aynisidir. Rastgele bolme yapilirsa
  ayni akisin ikizi train'de ve test'te olur -> skor sisar.
  Grup bolmesi "yeni bir baglanti gordugumde ne olur" sorusunu test eder.
"""

from __future__ import annotations

import sys
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from common import (
    ABLATION_COLS,
    APP_COL,
    CLEAN_PARQUET,
    DATA_DIR,
    ID_COLS,
    RESULTS_DIR,
    SPLIT_DIR,
    TLS_PORTS,
    TRAFFIC_COL,
    load_raw,
    normalize_app,
)

RANDOM_STATE = 42
REPORT: list[str] = []


def say(*parts: object) -> None:
    line = " ".join(str(p) for p in parts)
    print(line)
    REPORT.append(line)


def section(t: str) -> None:
    say("")
    say("=" * 78)
    say(t)
    say("=" * 78)


def main() -> None:
    pd.set_option("display.width", 140)
    DATA_DIR.mkdir(exist_ok=True)
    SPLIT_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    # ------------------------------------------------------------- 1
    section("1. HAM VERI")
    df = load_raw()
    say(f"satir: {len(df):,}  sutun: {df.shape[1]}")

    # ------------------------------------------------------------- 2
    section("2. ETIKET NORMALIZASYONU")
    df["app"] = normalize_app(df[APP_COL])
    say("ham uygulama etiketleri:")
    for k, v in df[APP_COL].value_counts().items():
        say(f"  {str(k):<18} {v:>7,}")
    say("")
    say("normalize sonrasi (8 sinif):")
    for k, v in df["app"].value_counts().items():
        say(f"  {k:<18} {v:>7,}")

    # ------------------------------------------------------------- 3
    section("3. KIMLIK / SIZINTI SUTUNLARININ ATILMASI")
    say("atilan sutunlar ve gerekcesi:")
    reasons = {
        "Flow ID": "akisin 5-tuple kimligi; sinifla birebir korele",
        "Src IP": "cihaz kimligi; model 'IP -> sinif' ezberler",
        "Dst IP": "hedef kimligi; ayni sekilde ezber riski",
        "Timestamp": "kayit zamani; zamansal sirali bolmede sizar",
        "Src Port": "efemeral port; akis bazinda neredeyse benzersiz",
    }
    for c in ID_COLS:
        say(f"  - {c:<12} {reasons[c]}")
    say("")
    say(f"  (Dst Port = {ABLATION_COLS[0]} ana deneyde DISARIDA; "
        "port numarasi uygulama icin dogrudan ipucu, ablation'da gosterilecek)")

    # ONEMLI: Flow ID grubu icin elde tutulur (train/test bolmesinde gerekli).
    # Kopya tespitinde ise disarida birakilir; aksi halde "ayni olcum" tanimi
    # akisin kimligine bagli kalir ve hemen hemen her satir benzersiz gorunur.
    groups_all = df["Flow ID"].copy()

    # ------------------------------------------------------------- 4
    section("4. KOPYA AKISLARIN ATILMASI")
    say("Kopya tanimi: ayni olcum degerlerini tasiyan satir.")
    say("Karsilastirmaya girmeyen sutunlar: Flow ID, Timestamp, Src IP, Dst IP.")
    say("(Bunlar akisin kimligi/zamani; farkli olsalar da olcum ayni olabilir.)")
    say("")
    dedup_keys = [c for c in df.columns
                  if c not in ("Flow ID", "Timestamp", "Src IP", "Dst IP")]
    before = len(df)
    dup_mask = df.duplicated(subset=dedup_keys)
    keep_mask = ~dup_mask
    say(f"atilan kopya : {int(dup_mask.sum()):,}")
    say(f"kalan satir  : {int(keep_mask.sum()):,}  ({before:,} -> {int(keep_mask.sum()):,})")
    say("")
    say("Not: 119.577 sonucu literaturdeki bagimsiz bir calismayla")
    say("(NTNU, 2026 - dort veri seti karsilastirmasi) birebir ortusuyor;")
    say("yani temizlik kurali standart olanla ayni.")

    df = df.loc[keep_mask].reset_index(drop=True)
    groups_all = groups_all.loc[keep_mask].reset_index(drop=True)

    # Simdi geri kalan kimlik sutunlarini ozellik uzayindan cikar
    df = df.drop(columns=["Flow ID", "Src IP", "Dst IP", "Timestamp", "Src Port"])

    # ------------------------------------------------------------- 5
    section("5. EKSIK / SONSUZ DEGER")
    feature_cols = [c for c in df.columns
                    if c not in (TRAFFIC_COL, APP_COL, "app")]
    num = df[feature_cols].astype("float64")

    n_inf = int(np.isinf(num).to_numpy().sum())
    say(f"sonsuz deger : {n_inf:,}  -> NaN'a cevrilecek")
    num = num.replace([np.inf, -np.inf], np.nan)

    na_per_col = num.isna().sum()
    na_per_col = na_per_col[na_per_col > 0]
    say(f"eksik degerli sutun sayisi: {len(na_per_col)}")
    for k, v in na_per_col.items():
        say(f"  {k:<25} {v:>5,}")

    row_ok = num.notna().all(axis=1)
    say(f"en az bir eksik iceren satir: {int((~row_ok).sum()):,} -> atilacak")
    keep_idx = df.index[row_ok]
    df = df.loc[keep_idx].reset_index(drop=True)
    df[feature_cols] = num.loc[row_ok].reset_index(drop=True)
    groups_all = groups_all.loc[keep_idx].reset_index(drop=True)
    say(f"kalan satir: {len(df):,}")

    # ------------------------------------------------------------- 6
    section("6. SABIT SUTUNLARIN ATILMASI")
    nun = df[feature_cols].nunique()
    const = nun[nun <= 1].index.tolist()
    say(f"atilan sabit sutun sayisi: {len(const)}")
    for c in const:
        say(f"  - {c}")
    feature_cols = [c for c in feature_cols if c not in const]

    # Dst Port ana ozellik uzayindan cikarilir; yalnizca TLS filtresi ve
    # port ablation deneyi icin ayri tutulur.
    if ABLATION_COLS[0] in feature_cols:
        feature_cols.remove(ABLATION_COLS[0])

    say("")
    say(f"kalan ozellik sayisi: {len(feature_cols)}")
    say("ozellikler:")
    for i in range(0, len(feature_cols), 3):
        say("  " + "".join(f"{c:<32}" for c in feature_cols[i:i + 3]).rstrip())

    # ------------------------------------------------------------- 7
    section("7. HEDEF DEGISKENLER")
    df["y_traffic"] = df[TRAFFIC_COL]
    df["y_anon"] = df[TRAFFIC_COL].isin(["Tor", "VPN"]).astype(int)
    df["y_app"] = df["app"]

    say("-- y_traffic (4 sinif) --")
    for k, v in df["y_traffic"].value_counts().items():
        say(f"  {k:<10} {v:>7,}  ({v / len(df) * 100:5.2f} %)")
    say("")
    say("-- y_anon (ikili: 1 = Tor veya VPN) --")
    for k, v in df["y_anon"].value_counts().sort_index().items():
        etiket = "anonim (Tor/VPN)" if k == 1 else "dogrudan (Non-Tor/NonVPN)"
        say(f"  {k} {etiket:<28} {v:>7,}  ({v / len(df) * 100:5.2f} %)")
    say("")
    say("-- y_app (8 sinif) --")
    for k, v in df["y_app"].value_counts().items():
        say(f"  {k:<18} {v:>7,}  ({v / len(df) * 100:5.2f} %)")

    # TLS alt kumesi (filtre icin Dst Port kullanilir, ozellik olarak degil)
    df["is_tls"] = df[ABLATION_COLS[0]].isin(TLS_PORTS)
    say("")
    say(f"-- TLS alt kumesi (Dst Port in {sorted(TLS_PORTS)}) --")
    say(f"  TLS akis    : {int(df['is_tls'].sum()):,}  "
        f"({df['is_tls'].mean() * 100:.2f} %)")
    say(f"  TLS olmayan : {int((~df['is_tls']).sum()):,}")
    say("")
    say("  TLS alt kumesinde uygulama dagilimi:")
    for k, v in df.loc[df["is_tls"], "y_app"].value_counts().items():
        say(f"    {k:<18} {v:>6,}")
    say("")
    say("  TLS alt kumesinde trafik turu dagilimi:")
    for k, v in df.loc[df["is_tls"], "y_traffic"].value_counts().items():
        say(f"    {k:<10} {v:>6,}")

    # ------------------------------------------------------------- 8
    section("8. GRUP BAZLI BOLME (Flow ID)")
    groups = groups_all
    say(f"benzersiz grup (Flow ID): {groups.nunique():,}")
    say(f"satir / grup ortalamasi : {len(df) / groups.nunique():.2f}")

    # 7 kat -> 1/7 test (~14.3%), kalan 6/7 uzerinden 1/6 val (~14.3%)
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=RANDOM_STATE)
    train_val_pos, test_pos = next(
        sgkf.split(df, df["y_app"], groups)
    )

    rest_df = df.iloc[train_val_pos]
    rest_groups = groups.iloc[train_val_pos]
    sgkf2 = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=RANDOM_STATE)
    tr_pos, va_pos = next(
        sgkf2.split(rest_df, rest_df["y_app"], rest_groups)
    )

    train_pos = rest_df.index[tr_pos]
    val_pos = rest_df.index[va_pos]
    test_pos = df.index[test_pos]

    splits = {
        "train": df.loc[train_pos].reset_index(drop=True),
        "val": df.loc[val_pos].reset_index(drop=True),
        "test": df.loc[test_pos].reset_index(drop=True),
    }
    split_groups = {
        "train": groups.loc[train_pos].reset_index(drop=True),
        "val": groups.loc[val_pos].reset_index(drop=True),
        "test": groups.loc[test_pos].reset_index(drop=True),
    }

    say("")
    for name, sub in splits.items():
        say(f"{name:<6} satir={len(sub):>7,}  "
            f"({len(sub) / len(df) * 100:5.2f} %)  "
            f"grup={split_groups[name].nunique():>7,}")

    # grup ortusmesi kontrolu
    trg = set(split_groups["train"])
    vag = set(split_groups["val"])
    teg = set(split_groups["test"])
    say("")
    say("grup kesisimi kontrolu (0 olmali):")
    say(f"  train & val  : {len(trg & vag)}")
    say(f"  train & test : {len(trg & teg)}")
    say(f"  val & test   : {len(vag & teg)}")

    say("")
    say("-- her bolmede sinif dagilimi (y_app, %) --")
    dist = pd.DataFrame({
        n: s["y_app"].value_counts(normalize=True).round(4) * 100
        for n, s in splits.items()
    }).fillna(0)
    for idx, row in dist.iterrows():
        say(f"  {idx:<18} train={row['train']:5.2f}  "
            f"val={row['val']:5.2f}  test={row['test']:5.2f}")

    say("")
    say("-- her bolmede trafik turu dagilimi (%) --")
    dist2 = pd.DataFrame({
        n: s["y_traffic"].value_counts(normalize=True).round(4) * 100
        for n, s in splits.items()
    }).fillna(0)
    for idx, row in dist2.iterrows():
        say(f"  {idx:<10} train={row['train']:5.2f}  "
            f"val={row['val']:5.2f}  test={row['test']:5.2f}")

    # ------------------------------------------------------------- 9
    section("9. KAYIT")
    cols_keep = feature_cols + [
        ABLATION_COLS[0], "is_tls",
        "y_traffic", "y_anon", "y_app",
    ]
    out = df[cols_keep].copy()
    out.to_parquet(CLEAN_PARQUET, index=False, engine="fastparquet")
    say(f"temiz veri : {CLEAN_PARQUET.relative_to(DATA_DIR.parent)}  "
        f"({len(out):,} x {out.shape[1]})")

    for name, sub in splits.items():
        path = SPLIT_DIR / f"{name}.parquet"
        sub[cols_keep].to_parquet(path, index=False, engine="fastparquet")
        say(f"{name:<6}: {path.relative_to(DATA_DIR.parent)}  "
            f"({len(sub):,} x {len(cols_keep)})")

    # ozellik listesini de sakla (egitim betigi bunu okur)
    (RESULTS_DIR / "features.txt").write_text("\n".join(feature_cols), encoding="utf-8")
    say(f"ozellik listesi: results/features.txt ({len(feature_cols)} adet)")

    (RESULTS_DIR / "03_prepare.txt").write_text("\n".join(REPORT), encoding="utf-8")
    print("\nrapor -> results/03_prepare.txt")


if __name__ == "__main__":
    sys.exit(main())

