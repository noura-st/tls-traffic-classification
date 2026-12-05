"""01 - Kesifsel veri analizi (EDA).

Amac: modele dokunmadan once veriyi tanimak.
  * kac akis, kac ozellik
  * etiket dagilimi (iki katman)
  * eksik / sonsuz deger
  * sabit sutun
  * birebir kopya akislar
  * kimlik sutunlarinin kardinalitesi (sizinti riski)
  * TLS portlarinin payi

Cikti: results/01_eda.txt + figures/*.png
"""

from __future__ import annotations

import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from common import (
    APP_COL,
    FIG_DIR,
    RESULTS_DIR,
    TLS_PORTS,
    TRAFFIC_COL,
    human_int,
    load_raw,
    normalize_app,
)

warnings.filterwarnings("ignore")
pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 100)

REPORT: list[str] = []


def say(*parts: object) -> None:
    line = " ".join(str(p) for p in parts)
    print(line)
    REPORT.append(line)


def section(title: str) -> None:
    say("")
    say("=" * 78)
    say(title)
    say("=" * 78)


def main() -> None:
    sns.set_theme(style="whitegrid", context="notebook")

    # ---------------------------------------------------------- yukleme
    section("1. VERI YUKLEME")
    df = load_raw()
    say(f"dosya           : data/Darknet.csv")
    say(f"satir x sutun   : {df.shape[0]:,} x {df.shape[1]}")
    say(f"bellek          : {df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
    say(f"ilk sutunlar    : {list(df.columns[:7])}")
    say(f"son iki sutun   : {list(df.columns[-2:])}")

    # ------------------------------------------------------ ozellik grubu
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    object_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
    say("")
    say(f"sayisal ozellik : {len(numeric_cols)}")
    say(f"metin ozellik   : {len(object_cols)} -> {object_cols}")

    # ------------------------------------------------------- etiketler
    section("2. ETIKET DAGILIMI")

    say("-- 1. katman: trafik turu (Label) --")
    tr = df[TRAFFIC_COL].value_counts(dropna=False)
    for k, v in tr.items():
        say(f"  {k:<10} {v:>7,}  ({v / len(df) * 100:5.2f} %)")

    say("")
    say("-- 2. katman: uygulama (Label.1), HAM --")
    for k, v in df[APP_COL].value_counts(dropna=False).items():
        say(f"  {str(k):<18} {v:>7,}  ({v / len(df) * 100:5.2f} %)")

    app = normalize_app(df[APP_COL])
    say("")
    say("-- 2. katman: uygulama, NORMALIZE (8 sinif) --")
    for k, v in app.value_counts().items():
        say(f"  {k:<18} {v:>7,}  ({v / len(df) * 100:5.2f} %)")

    say("")
    say(f"normalize sonrasi sinif sayisi: {app.nunique()}")
    say(f"en kalabalik / en seyrek oran : "
        f"{app.value_counts().iloc[0] / app.value_counts().iloc[-1]:.1f} : 1")

    # ------------------------------------------------------ eksik deger
    section("3. EKSIK VE SONSUZ DEGER")
    na = df.isna().sum()
    na = na[na > 0].sort_values(ascending=False)
    if len(na):
        for k, v in na.head(10).items():
            say(f"  {k:<35} {v:>6,} eksik  ({v / len(df) * 100:5.2f} %)")
    else:
        say("  eksik deger yok")

    say("")
    say("-- sonsuz (inf) deger tasiyan sutunlar --")
    num = df[numeric_cols].astype("float64")
    inf_counts = np.isinf(num).sum()
    inf_counts = inf_counts[inf_counts > 0].sort_values(ascending=False)
    if len(inf_counts):
        for k, v in inf_counts.items():
            say(f"  {k:<35} {v:>6,} inf  ({v / len(df) * 100:5.2f} %)")
    else:
        say("  inf yok")

    # -------------------------------------------------------- sabitler
    section("4. SABIT (TEK DEGERLI) SUTUNLAR")
    nun = df.nunique()
    const = nun[nun <= 1]
    say(f"sabit sutun sayisi: {len(const)}")
    for k in const.index:
        say(f"  {k:<35} deger={df[k].iloc[0]!r}")

    # ------------------------------------------------------- kopyalar
    section("5. BIREBIR KOPYA AKISLAR")
    say("Ayni akisin birden fazla satirda tekrarlanmasi, train/test")
    say("ayriminda ayni ornegin iki tarafa da dusmesine yol acar -> sisirilmis skor.")
    say("")
    full_dup = df.duplicated().sum()
    say(f"tum sutunlar ayni          : {full_dup:,}  ({full_dup / len(df) * 100:.2f} %)")

    noid_dup = df.drop(columns=["Flow ID"]).duplicated().sum()
    say(f"Flow ID haric ayni         : {noid_dup:,}  ({noid_dup / len(df) * 100:.2f} %)")

    feat_dup = df.drop(columns=["Flow ID", "Timestamp"]).duplicated().sum()
    say(f"Flow ID + Timestamp haric  : {feat_dup:,}  ({feat_dup / len(df) * 100:.2f} %)")

    # ---------------------------------------------------- kardinalite
    section("6. KIMLIK SUTUNLARININ KARDINALITESI (SIZINTI RISKI)")
    for c in ["Flow ID", "Src IP", "Src Port", "Dst IP", "Dst Port", "Protocol", "Timestamp"]:
        say(f"  {c:<12} benzersiz={df[c].nunique():>7,}  ornek={df[c].iloc[0]!r}")
    say("")
    say("Yorum: Src IP 10.152.152.11 tek basina trafigin buyuk kismini")
    say("olusturuyorsa, model 'IP -> sinif' ezberi yapar. Bu yuzden IP,")
    say("Flow ID, Timestamp ve efemeral Src Port ana deneyden cikarilacak.")

    # ------------------------------------------------------- protokol
    section("7. PROTOKOL VE PORTLAR")
    say("-- Protocol (IANA numarasi) --")
    for k, v in df["Protocol"].value_counts().sort_index().items():
        name = {0: "HOPOPT/other", 6: "TCP", 17: "UDP"}.get(k, "?")
        say(f"  {k:<3} {name:<12} {v:>7,}  ({v / len(df) * 100:5.2f} %)")

    say("")
    say("-- en sik 20 hedef port --")
    for k, v in df["Dst Port"].value_counts().head(20).items():
        say(f"  {k:<6} {v:>7,}  ({v / len(df) * 100:5.2f} %)")

    # ---------------------------------------------------------- TLS
    section("8. TLS PORTLARI")
    tls_mask = df["Dst Port"].isin(TLS_PORTS)
    n_tls = int(tls_mask.sum())
    say(f"TLS port seti: {sorted(TLS_PORTS)}")
    say(f"TLS portuna giden akis: {n_tls:,} / {len(df):,}  ({n_tls / len(df) * 100:.2f} %)")
    say("")
    say("-- TLS akislarinin uygulama dagilimi --")
    for k, v in app[tls_mask].value_counts().items():
        say(f"  {k:<18} {v:>7,}  ({v / n_tls * 100:5.2f} %)")
    say("")
    say("-- TLS akislarinin trafik turu dagilimi --")
    for k, v in df.loc[tls_mask, TRAFFIC_COL].value_counts().items():
        say(f"  {k:<10} {v:>7,}  ({v / n_tls * 100:5.2f} %)")
    say("")
    say(f"TLS olmayan akis: {len(df) - n_tls:,}  "
        f"({(len(df) - n_tls) / len(df) * 100:.2f} %)")

    # --------------------------------------------------------- ozet
    section("9. ONE CIKAN SAYISAL OZELLIKLER (describe)")
    key = ["Flow Duration", "Total Fwd Packet", "Total Bwd packets",
           "Flow Bytes/s", "Flow Packets/s", "Average Packet Size",
           "Packet Length Mean", "Down/Up Ratio"]
    desc = df[key].describe().T[["mean", "std", "min", "50%", "max"]]
    for idx, row in desc.iterrows():
        say(f"  {idx:<20} mean={row['mean']:>14.2f}  median={row['50%']:>12.2f}  "
            f"max={row['max']:>16.2f}")

    # -------------------------------------------------------- grafikler
    section("10. GRAFIKLER")
    FIG_DIR.mkdir(exist_ok=True)

    # (a) iki katmanli etiket dagilimi
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    tr.plot.bar(ax=axes[0], color="#3b6ea5", rot=0)
    axes[0].set_title("1. katman - Trafik turu")
    axes[0].set_ylabel("akis sayisi")
    for p in axes[0].patches:
        axes[0].annotate(f"{int(p.get_height()):,}",
                         (p.get_x() + p.get_width() / 2, p.get_height()),
                         ha="center", va="bottom", fontsize=8)

    order = app.value_counts().index
    app.value_counts().loc[order].plot.bar(ax=axes[1], color="#c0603a", rot=35)
    axes[1].set_title("2. katman - Uygulama (normalize)")
    axes[1].set_ylabel("akis sayisi")
    for p in axes[1].patches:
        axes[1].annotate(f"{int(p.get_height()):,}",
                         (p.get_x() + p.get_width() / 2, p.get_height()),
                         ha="center", va="bottom", fontsize=7)
    fig.suptitle("CIC-Darknet2020 etiket dagilimi", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_label_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    say("  figures/01_label_distribution.png")

    # (b) en sik portlar
    fig, ax = plt.subplots(figsize=(9, 4.5))
    top = df["Dst Port"].value_counts().head(15)
    colors = ["#c0603a" if p in TLS_PORTS else "#3b6ea5" for p in top.index]
    top.plot.bar(ax=ax, color=colors, rot=0)
    ax.set_title("En sik 15 hedef port (kirmizi = TLS portu)")
    ax.set_xlabel("Dst Port")
    ax.set_ylabel("akis sayisi")
    for p in ax.patches:
        ax.annotate(f"{int(p.get_height()):,}",
                    (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_top_ports.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    say("  figures/01_top_ports.png")

    # (c) sinifa gore akis suresi (log)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    plot_df = pd.DataFrame({"app": app, "duration_ms": df["Flow Duration"] / 1000.0})
    sns.boxplot(data=plot_df, x="app", y="duration_ms", ax=ax,
                order=list(app.value_counts().index), showfliers=False,
                color="#8fb3d9")
    ax.set_yscale("log")
    ax.set_title("Uygulama sinifina gore akis suresi (ms, log olcek)")
    ax.set_xlabel("")
    ax.set_ylabel("akis suresi (ms)")
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_duration_by_app.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    say("  figures/01_duration_by_app.png")

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "01_eda.txt"
    out.write_text("\n".join(REPORT), encoding="utf-8")
    print()
    print(f"rapor -> {out}")


if __name__ == "__main__":
    sys.exit(main())
