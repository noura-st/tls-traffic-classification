"""05 - Ablation ve TLS alt kumesi deneyleri.

Uc deney:

A) PORT ABLATION
   Dst Port'u modele verirsek ne olur? Port numarasi uygulama icin
   dogrudan ipucu (443 -> Browsing, 51413 -> P2P). Model bunu ezberlerse
   yuksek skor alir ama yeni/rastgele portlarda coker.
   Karsilastirma: portsuz vs portlu Random Forest.
   Beklenen: uygulama gorevinde port buyuk fark yaratir, anonimlik
   gorevinde daha az.

B) TLS ALT KUMESI
   Sadece TLS portlarina giden akislarda (443, 465, 993, ...) modelleri
   sinayalim. Bu, projenin ana iddiasi: "sifreli trafikte de
   siniflandirma yapilabiliyor". Sifre cozulmedigi icin sadece akis
   istatistikleri kullaniliyor.
   Not: Bu alt kume daha once egitimde gorulmus akislari da icerir;
   bu yuzden sonuc "gorev zorlugu" gostergesidir, tam bir genelleme
   testi degildir. Bunu raporda acikca belirtiyoruz.

C) OZELLIK GRUBU ABLATION
   Ozellikleri anlamli gruplara ayirip her grubun katkisini olcelim:
     - hacim  : paket/bayt sayilari, sure
     - zamanlama: IAT (paketler arasi sure), idle/active
     - boyut  : paket boyu istatistikleri
     - bayrak : TCP bayrak sayaclari
     - pencere: init window bytes, segment size
   Hangi grup tek basina ne kadar ayirt edici?
"""

from __future__ import annotations

import sys
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import RobustScaler

from common import FIG_DIR, RESULTS_DIR, SPLIT_DIR

warnings.filterwarnings("ignore")

SEED = 42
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


def signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def prep(train, test, cols):
    xtr = signed_log(train[cols].to_numpy(dtype=np.float64))
    xte = signed_log(test[cols].to_numpy(dtype=np.float64))
    sc = RobustScaler().fit(xtr)
    return sc.transform(xtr).astype(np.float32), sc.transform(xte).astype(np.float32)


# ------------------------------------------------------------ ozellik gruplari
FEATURE_GROUPS = {
    "hacim": [
        "Flow Duration", "Total Fwd Packet", "Total Bwd packets",
        "Total Length of Fwd Packet", "Total Length of Bwd Packet",
        "Flow Bytes/s", "Flow Packets/s", "Fwd Packets/s", "Bwd Packets/s",
        "Subflow Fwd Packets", "Subflow Fwd Bytes", "Subflow Bwd Bytes",
        "Fwd Act Data Pkts",
    ],
    "zamanlama": [
        "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
        "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
        "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
        "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
    ],
    "boyut": [
        "Fwd Packet Length Max", "Fwd Packet Length Min", "Fwd Packet Length Mean",
        "Fwd Packet Length Std", "Bwd Packet Length Max", "Bwd Packet Length Min",
        "Bwd Packet Length Mean", "Bwd Packet Length Std",
        "Packet Length Min", "Packet Length Max", "Packet Length Mean",
        "Packet Length Std", "Packet Length Variance", "Average Packet Size",
    ],
    "bayrak": [
        "Fwd PSH Flags", "FIN Flag Count", "SYN Flag Count", "RST Flag Count",
        "PSH Flag Count", "ACK Flag Count",
    ],
    "pencere": [
        "FWD Init Win Bytes", "Bwd Init Win Bytes", "Fwd Seg Size Min",
        "Fwd Header Length", "Bwd Header Length",
        "Fwd Segment Size Avg", "Bwd Segment Size Avg",
        "Bwd Packet/Bulk Avg", "Bwd Bulk Rate Avg", "Down/Up Ratio",
        "Protocol",
    ],
}


def main() -> None:
    FIG_DIR.mkdir(exist_ok=True)

    feature_cols = [l.strip() for l in
                    (RESULTS_DIR / "features.txt").read_text(encoding="utf-8").splitlines()
                    if l.strip()]

    tr = pd.read_parquet(SPLIT_DIR / "train.parquet", engine="fastparquet")
    te = pd.read_parquet(SPLIT_DIR / "test.parquet", engine="fastparquet")

    rows = []

    # ================================================================ A
    section("A. PORT ABLATION (Dst Port dahil / haric)")
    say("Soru: model port numarasini ezberliyor mu?")
    say("")

    for target, tag in [("y_app", "uygulama"), ("y_anon", "anonim"), ("y_traffic", "trafik")]:
        classes = sorted(tr[target].unique())
        c2i = {c: i for i, c in enumerate(classes)}
        ytr = np.array([c2i[v] for v in tr[target]])
        yte = np.array([c2i[v] for v in te[target]])

        for label, cols in [
            ("portsuz (62 ozellik)", feature_cols),
            ("portlu  (63 ozellik)", feature_cols + ["Dst Port"]),
        ]:
            xtr, xte = prep(tr, te, cols)
            rf = RandomForestClassifier(
                n_estimators=200, class_weight="balanced_subsample",
                n_jobs=-1, random_state=SEED, min_samples_leaf=2,
            )
            rf.fit(xtr, ytr)
            f1 = f1_score(yte, rf.predict(xte), average="macro", zero_division=0)
            rows.append({"deney": "port_ablation", "gorev": tag,
                         "kosul": label, "macro_f1": f1})
            say(f"  {tag:<10} {label:<22} macro-F1 = {f1:.4f}")

    # port ne kadar tek basina ayirt edici?
    say("")
    say("-- tek basina Dst Port'un ayirt ediciligi (karar agaci) --")
    from sklearn.tree import DecisionTreeClassifier
    for target, tag in [("y_app", "uygulama"), ("y_anon", "anonim")]:
        classes = sorted(tr[target].unique())
        c2i = {c: i for i, c in enumerate(classes)}
        ytr = np.array([c2i[v] for v in tr[target]])
        yte = np.array([c2i[v] for v in te[target]])
        dt = DecisionTreeClassifier(max_depth=3, class_weight="balanced",
                                    random_state=SEED)
        dt.fit(tr[["Dst Port"]], ytr)
        f1 = f1_score(yte, dt.predict(te[["Dst Port"]]), average="macro",
                      zero_division=0)
        say(f"  {tag:<10} sadece Dst Port -> macro-F1 = {f1:.4f}")

    # ================================================================ B
    section("B. TLS ALT KUMESI")
    say("Sadece TLS portlarina giden akislar uzerinde degerlendirme.")
    say("Bu alt kume train'de de var; amac 'sifreli akista gorev ne kadar")
    say("zor' sorusunu olcmek, tam genelleme testi degil.")
    say("")

    tls_test = te[te["is_tls"]].reset_index(drop=True)
    say(f"test TLS akis sayisi: {len(tls_test):,} / {len(te):,} "
        f"({len(tls_test) / len(te) * 100:.2f} %)")
    say("")

    for target, tag in [("y_app", "uygulama"), ("y_anon", "anonim")]:
        classes = sorted(tr[target].unique())
        c2i = {c: i for i, c in enumerate(classes)}
        ytr = np.array([c2i[v] for v in tr[target]])
        y_tls = np.array([c2i[v] for v in tls_test[target]])

        xtr, xtls = prep(tr, tls_test, feature_cols)
        rf = RandomForestClassifier(
            n_estimators=200, class_weight="balanced_subsample",
            n_jobs=-1, random_state=SEED, min_samples_leaf=2,
        )
        rf.fit(xtr, ytr)
        pred = rf.predict(xtls)
        f1 = f1_score(y_tls, pred, average="macro", zero_division=0)
        rows.append({"deney": "tls_subset", "gorev": tag,
                     "kosul": "sadece TLS", "macro_f1": f1})
        say(f"  {tag:<10} TLS alt kumesi macro-F1 = {f1:.4f}")

        # sinif bazli
        from sklearn.metrics import classification_report
        rep = classification_report(y_tls, pred, target_names=[str(c) for c in classes],
                                    output_dict=True, zero_division=0)
        for c in classes:
            key = str(c)
            if key in rep:
                say(f"      {key:<18} recall={rep[key]['recall']:.4f}  "
                    f"f1={rep[key]['f1-score']:.4f}")

        say(f"      TLS test sinif dagilimi: "
            + ", ".join(f"{c}={int((y_tls == i).sum())}" for i, c in enumerate(classes)))

    # ================================================================ C
    section("C. OZELLIK GRUBU ABLATION")
    say("Her grup tek basina ne kadar ayirt edici?")
    say("")

    target = "y_app"
    classes = sorted(tr[target].unique())
    c2i = {c: i for i, c in enumerate(classes)}
    ytr = np.array([c2i[v] for v in tr[target]])
    yte = np.array([c2i[v] for v in te[target]])

    grp_rows = []
    for gname, gcols in FEATURE_GROUPS.items():
        gcols = [c for c in gcols if c in feature_cols]
        if not gcols:
            continue
        xtr, xte = prep(tr, te, gcols)
        rf = RandomForestClassifier(n_estimators=150, class_weight="balanced_subsample",
                                    n_jobs=-1, random_state=SEED, min_samples_leaf=2)
        rf.fit(xtr, ytr)
        f1 = f1_score(yte, rf.predict(xte), average="macro", zero_division=0)
        grp_rows.append({"grup": gname, "ozellik": len(gcols), "macro_f1": f1})
        say(f"  {gname:<12} ({len(gcols):>2} ozellik)  macro-F1 = {f1:.4f}")

    # tek tek en onemli ozellikler
    say("")
    say("-- tum ozelliklerle egitilen RF'de en onemli 15 ozellik --")
    xtr, xte = prep(tr, te, feature_cols)
    rf = RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                                n_jobs=-1, random_state=SEED, min_samples_leaf=2)
    rf.fit(xtr, ytr)
    imp = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False)
    for name, val in imp.head(15).items():
        say(f"  {name:<32} {val:.4f}")

    fig, ax = plt.subplots(figsize=(9, 5))
    imp.head(15)[::-1].plot.barh(ax=ax, color="#3b6ea5")
    ax.set_xlabel("Gini onemi")
    ax.set_title("Uygulama siniflandirmasinda en onemli 15 ozellik")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    say("  figures/05_feature_importance.png")

    # grafik: ozellik grubu katkisi
    fig, ax = plt.subplots(figsize=(8, 4))
    gdf = pd.DataFrame(grp_rows).sort_values("macro_f1")
    ax.barh(gdf["grup"], gdf["macro_f1"], color="#c0603a")
    ax.set_xlabel("macro-F1 (tek grup)")
    ax.set_title("Ozellik grubu katkisi - uygulama siniflandirmasi")
    ax.set_xlim(0, 1)
    for i, (v, n) in enumerate(zip(gdf["macro_f1"], gdf["ozellik"])):
        ax.text(v + 0.01, i, f"{v:.3f}  ({n} ozellik)", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_group_ablation.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    say("  figures/05_group_ablation.png")

    # grafik: port ablation
    pdf = pd.DataFrame([r for r in rows if r["deney"] == "port_ablation"])
    if len(pdf):
        fig, ax = plt.subplots(figsize=(8, 4))
        tasks = pdf["gorev"].unique()
        w = 0.35
        for i, cond in enumerate(pdf["kosul"].unique()):
            vals = [pdf[(pdf["gorev"] == t) & (pdf["kosul"] == cond)]["macro_f1"].iloc[0]
                    for t in tasks]
            ax.bar(np.arange(len(tasks)) + (i - 0.5) * w, vals, w, label=cond)
        ax.set_xticks(range(len(tasks)))
        ax.set_xticklabels(tasks)
        ax.set_ylabel("macro-F1")
        ax.set_ylim(0, 1)
        ax.set_title("Dst Port'un etkisi")
        ax.legend(fontsize=8)
        for cont in ax.containers:
            ax.bar_label(cont, fmt="%.3f", fontsize=7)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "05_port_ablation.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        say("  figures/05_port_ablation.png")

    pd.DataFrame(rows).to_csv(RESULTS_DIR / "05_ablation.csv", index=False)
    pd.DataFrame(grp_rows).to_csv(RESULTS_DIR / "05_groups.csv", index=False)
    (RESULTS_DIR / "05_ablation.txt").write_text("\n".join(REPORT), encoding="utf-8")
    print("\nrapor -> results/05_ablation.txt")


if __name__ == "__main__":
    sys.exit(main())
