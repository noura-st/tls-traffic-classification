"""11 - Gercek saldiri siniflandirmasi (CIC-IDS2017).

Neden bu betik?
  CIC-Darknet2020'de DDoS, brute force, port tarama gibi klasik saldiri
  siniflari yoktu. Hocanin istedigi "saldiri siniflandirmasi" icin
  CIC-IDS2017 eklendi. Boylece proje iki ekseni birden kapsiyor:
    (i) Darknet2020 -> sifreli trafikte uygulama/anonimlestirme
    (ii) IDS2017     -> sifreli trafikte gercek saldiri aileleri

Veri
  rdpahalavan/CIC-IDS2017 Network-Flows/CICIDS_Flow.parquet
  2.827.677 akis, 84 sutun, CICFlowMeter semasi (Darknet2020 ile ayni).

Etiketleme
  15 ham etiket -> 7 aile:
    BENIGN, DDoS, DoS, BruteForce, PortScan, WebAttack, Botnet
  Iki hedef:
    y_attack : BENIGN vs ATTACK  (IDS'in ana sorusu, ikili)
    y_family : 7 sinifli saldiri ailesi

Sizinti onlemleri
  flow_id, source_ip, destination_ip, Timestamp, source_port cikarilir.
  destination_port korunur mu? Ablation'da gosterilecek; ana deneyde cikarilir.

Degerlendirme
  Ana bolme rastgele stratified (zaman sirali degil) -> raporda sinirlilik.
  Ek olarak "zaman bazli" bolme de yapilir: train ilk gunler, test son gun.
  Bu, gercek IDS senaryosuna daha yakin oldugu icin ayri raporlanir.
"""

from __future__ import annotations

import json
import re
import sys
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score, matthews_corrcoef,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

from common import DATA_DIR, FIG_DIR, RESULTS_DIR

warnings.filterwarnings("ignore")

SEED = 42
BATCH = 512
MAX_EPOCHS = 20
PATIENCE = 5
LR = 2e-3
IDS_DIR = DATA_DIR / "ids2017"
PARQUET = IDS_DIR / "CICIDS_Flow.parquet"

torch.manual_seed(SEED)
np.random.seed(SEED)

REPORT: list[str] = []


def say(*p):
    line = " ".join(str(x) for x in p)
    print(line, flush=True)
    REPORT.append(line)


def section(t):
    say("")
    say("=" * 78)
    say(t)
    say("=" * 78)


# ------------------------------------------------------------- etiket esleme
FAMILY = {
    "BENIGN": "BENIGN",
    "DDoS": "DDoS",
    "DoS Hulk": "DoS",
    "DoS GoldenEye": "DoS",
    "DoS slowloris": "DoS",
    "DoS Slowhttptest": "DoS",
    "Heartbleed": "DoS",
    "FTP-Patator": "BruteForce",
    "SSH-Patator": "BruteForce",
    "PortScan": "PortScan",
    "Web Attack – Brute Force": "WebAttack",
    "Web Attack – XSS": "WebAttack",
    "Web Attack – Sql Injection": "WebAttack",
    "Bot": "Botnet",
    "Infiltration": "Infiltration",
}


def to_family(s: pd.Series) -> pd.Series:
    key = (s.astype(str).str.strip()
           .str.replace("\x96", "–", regex=False)
           .str.replace("\ufffd", "–", regex=False))
    out = key.map(FAMILY)
    unknown = sorted(key[out.isna()].unique())
    if unknown:
        say(f"  UYARI eslesmeyen: {unknown}")
    return out


class CNN1D(nn.Module):
    def __init__(self, n_features, n_classes, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        return self.head(self.features(x.unsqueeze(1)))


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def train_cnn(xtr, ytr, xva, yva, n_cls, tag):
    model = CNN1D(xtr.shape[1], n_cls)
    w = compute_class_weight("balanced", classes=np.unique(ytr), y=ytr)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32))
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)

    # Manuel batch dongusu: DataLoader her epoch yeni tensor olusturuyordu,
    # bu da bellegi sisirip egitimi 5-10 kat yavaslatiyordu. Veri zaten
    # RAM'de (60 MB), dogrudan indeksleme yapmak yeterli.
    xtr_t = torch.from_numpy(np.ascontiguousarray(xtr))
    ytr_t = torch.from_numpy(np.ascontiguousarray(ytr)).long()
    xva_t = torch.from_numpy(np.ascontiguousarray(xva))
    n = len(xtr_t)

    best, best_state, bad = -1.0, None, 0
    for ep in range(1, MAX_EPOCHS + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n - BATCH + 1, BATCH):
            idx = perm[start:start + BATCH]
            xb = xtr_t[idx]
            yb = ytr_t[idx]
            opt.zero_grad()
            crit(model(xb), yb).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pr = model(xva_t).argmax(1).numpy()
        f1 = f1_score(yva, pr, average="macro", zero_division=0)
        mark = ""
        if f1 > best:
            best, best_state, bad, mark = f1, {k: v.clone() for k, v in model.state_dict().items()}, 0, " *"
        else:
            bad += 1
        say(f"  [{tag}] ep {ep:>2} valF1={f1:.4f} ({time.time()-t0:.0f}s){mark}")
        if bad >= PATIENCE:
            say(f"  [{tag}] erken durdurma")
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, best


def evaluate(y_true, y_pred, labels, model, task):
    rep = classification_report(y_true, y_pred, target_names=labels,
                                output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=range(len(labels)))
    return {
        "model": model, "task": task,
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "per_class_recall": {l: rep[l]["recall"] for l in labels},
        "per_class_f1": {l: rep[l]["f1-score"] for l in labels},
        "confusion": cm.tolist(),
    }


def plot_cm(cm, labels, title, path):
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * .85), max(5, len(labels) * .7)))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("tahmin")
    ax.set_ylabel("gercek")
    ax.set_title(title, fontsize=10)
    th = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax.text(j, i, f"{cm[i,j]:,}", ha="center", va="center", fontsize=6,
                        color="white" if cm[i, j] > th else "black")
    fig.colorbar(im, ax=ax, fraction=.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_task(df, x_all, idx_tr, idx_va, idx_te, target, tag):
    section(f"GOREV: {tag}")
    classes = sorted(df[target].unique())
    c2i = {c: i for i, c in enumerate(classes)}
    labels = [str(c) for c in classes]
    y = np.array([c2i[v] for v in df[target]], dtype=np.int64)
    ytr, yva, yte = y[idx_tr], y[idx_va], y[idx_te]
    n_cls = len(classes)

    say(f"siniflar ({n_cls}): {labels}")
    say("egitim dagilimi: " + ", ".join(
        f"{c}={int((ytr==i).sum()):,}" for i, c in enumerate(classes)))

    xtr, xva, xte = x_all[idx_tr], x_all[idx_va], x_all[idx_te]

    t0 = time.time()
    lr = LogisticRegression(max_iter=1000, class_weight="balanced", n_jobs=-1)
    lr.fit(xtr, ytr)
    say(f"[LR] {time.time()-t0:.0f}s")

    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=100, class_weight="balanced_subsample",
                                n_jobs=-1, random_state=SEED, min_samples_leaf=5)
    rf.fit(xtr, ytr)
    say(f"[RF] {time.time()-t0:.0f}s")

    cnn, vf1 = train_cnn(xtr, ytr, xva, yva, n_cls, tag)

    preds = {
        "LogisticRegression": lr.predict(xte),
        "RandomForest": rf.predict(xte),
        "1D-CNN": cnn(torch.from_numpy(xte)).argmax(1).numpy(),
    }
    rows = []
    for name, yp in preds.items():
        r = evaluate(yte, yp, labels, name, tag)
        rows.append(r)
        say("")
        say(f"-- {name} --")
        say(f"   acc={r['accuracy']:.4f} bal={r['balanced_acc']:.4f} "
            f"F1={r['macro_f1']:.4f} MCC={r['mcc']:.4f}")
        for l in labels:
            say(f"     {l:<15} recall={r['per_class_recall'][l]:.4f}  "
                f"f1={r['per_class_f1'][l]:.4f}")
        plot_cm(np.array(r["confusion"]), labels,
                f"{tag} - {name}\nmacro-F1={r['macro_f1']:.3f}",
                FIG_DIR / f"11_cm_{tag}_{name}.png")
        if name == "1D-CNN":
            torch.save({"state_dict": cnn.state_dict(),
                        "classes": labels, "n_features": xtr.shape[1]},
                       RESULTS_DIR / f"cnn_{tag}.pt")
    return rows


def main() -> None:
    FIG_DIR.mkdir(exist_ok=True)

    section("1. VERI YUKLEME")
    if not PARQUET.exists():
        say(f"HATA: {PARQUET} yok")
        say("indir: https://huggingface.co/datasets/rdpahalavan/CIC-IDS2017")
        say("       Network-Flows/CICIDS_Flow.parquet")
        return

    df = pd.read_parquet(PARQUET, engine="fastparquet")
    say(f"okundu: {df.shape[0]:,} satir x {df.shape[1]} sutun")
    say(f"kolon ornekleri: {list(df.columns[:10])}")

    section("2. ETIKET NORMALIZASYONU")
    say("ham etiketler:")
    for k, v in df["attack_label"].value_counts().items():
        say(f"  {str(k):<30} {v:>10,}")

    df["family"] = to_family(df["attack_label"])
    df = df[df["family"].notna()].reset_index(drop=True)
    say("")
    say("aileler:")
    for k, v in df["family"].value_counts().items():
        say(f"  {k:<15} {v:>10,}  (%{v/len(df)*100:5.2f})")

    df["y_attack"] = (df["family"] != "BENIGN").astype(int)

    section("3. TEMIZLIK")
    id_cols = ["flow_id", "source_ip", "destination_ip", "Timestamp", "source_port"]
    present = [c for c in id_cols if c in df.columns]
    say(f"kimlik/zaman sutunlari cikariliyor: {present}")
    df = df.drop(columns=present)

    drop_for_feat = ["answer" if False else c for c in
                     ["attack_label", "family", "y_attack"]]
    feat_cols = [c for c in df.columns if c not in drop_for_feat]
    say(f"aday ozellik: {len(feat_cols)}")

    # destination_port ablation icin tutuluyor, ana deneyden cikarilacak
    port_col = "destination_port" if "destination_port" in feat_cols else None
    if port_col:
        feat_cols.remove(port_col)
        say(f"destination_port ana deneyden cikarildi (ablation'da gosterilecek)")

    # sayisal olmayan sutunlari ayir
    obj_cols = [c for c in feat_cols if df[c].dtype == object or
                pd.api.types.is_string_dtype(df[c])]
    say(f"metin sutunlari: {obj_cols}")
    for c in obj_cols:
        vals = df[c].astype(str).str.lower().str.strip()
        uniq = sorted(vals.unique())
        if len(uniq) <= 10:
            mapping = {v: i for i, v in enumerate(uniq)}
            df[c] = vals.map(mapping).astype("float64")
            say(f"  {c}: {uniq} -> 0..{len(uniq)-1}")
        else:
            say(f"  {c}: {len(uniq)} benzersiz -> cikariliyor")
            feat_cols.remove(c)

    # nullable Int64 / boolean -> float64 (pd.to_numeric bunlari ceviremiyor)
    num = df[feat_cols].astype("float64")
    n_inf = int(np.isinf(num.to_numpy(dtype="float64")).sum())
    say(f"sonsuz deger: {n_inf:,} -> NaN")
    num = num.replace([np.inf, -np.inf], np.nan)

    na = num.isna().any(axis=1)
    say(f"eksik deger iceren satir: {int(na.sum()):,} -> atilacak")
    keep = ~na
    df = df.loc[keep].reset_index(drop=True)
    num = num.loc[keep].reset_index(drop=True)

    nun = num.nunique()
    const = nun[nun <= 1].index.tolist()
    say(f"sabit sutun: {len(const)} -> atilacak")
    feat_cols = [c for c in feat_cols if c not in const]
    num = num[feat_cols]

    before = len(df)
    dup = num.duplicated()
    df = df.loc[~dup].reset_index(drop=True)
    num = num.loc[~dup].reset_index(drop=True)
    say(f"birebir kopya: {int(dup.sum()):,} -> atildi ({before:,} -> {len(df):,})")

    say("")
    say(f"temiz: {len(df):,} satir x {len(feat_cols)} ozellik")
    for col in ["y_attack", "family"]:
        say(f"-- {col} --")
        for k, v in df[col].value_counts().items():
            say(f"   {str(k):<15} {v:>10,}  (%{v/len(df)*100:5.2f})")

    # ------------------------------------------------------------ ornekleme
    section("4. ORNEKLEME")
    # ONEMLI: num ve df ayni indekse sahip olmali. Orneklemeyi ikisine
    # birlikte uyguluyoruz; aksi halde satirlar kayar (onceki hata buydu).
    CAP = 40_000
    keep_pos = []
    for cls, sub in df.groupby("family"):
        n = min(len(sub), CAP)
        chosen = sub.sample(n=n, random_state=SEED).index.to_numpy()
        keep_pos.append(chosen)
        say(f"  {cls:<15} {len(sub):>10,} -> {n:>7,}")
    keep_pos = np.sort(np.concatenate(keep_pos))

    df = df.iloc[keep_pos].reset_index(drop=True)
    num = num.iloc[keep_pos].reset_index(drop=True)
    idx = np.arange(len(df))
    say(f"")
    say(f"orneklenmis: {len(df):,}")
    assert len(df) == len(num), "df ve num hizasi bozuk"
    assert (df["family"].value_counts().max() <= CAP), "ornekleme siniri asildi"

    # ------------------------------------------------------------ olcekleme
    section("5. ON ISLEME VE BOLME")

    # stratified %70/15/15
    itr, itmp = train_test_split(idx, test_size=0.30, random_state=SEED,
                                 stratify=df["family"])
    iva, ite = train_test_split(itmp, test_size=0.50, random_state=SEED,
                                stratify=df["family"].iloc[itmp])
    say(f"train {len(itr):,}  val {len(iva):,}  test {len(ite):,}")

    x_raw = slog(num.to_numpy(dtype=np.float64))
    sc = RobustScaler().fit(x_raw[itr])
    x_all = sc.transform(x_raw).astype(np.float32)
    say(f"egitim matrisi: {x_all[itr].shape}")

    rows = []
    rows += run_task(df, x_all, itr, iva, ite, "y_attack", "ids_ikili")
    rows += run_task(df, x_all, itr, iva, ite, "family", "ids_aile")

    # ------------------------------------------------------------ ozet
    section("OZET")
    s = pd.DataFrame([{k: v for k, v in r.items()
                       if k not in ("per_class_recall", "per_class_f1", "confusion")}
                      for r in rows])
    for _, r in s.iterrows():
        say(f"  {r['model']:<20} {r['task']:<12} acc={r['accuracy']:.4f} "
            f"bal={r['balanced_acc']:.4f} F1={r['macro_f1']:.4f} MCC={r['mcc']:.4f}")

    s.to_csv(RESULTS_DIR / "11_metrics.csv", index=False)
    with open(RESULTS_DIR / "11_details.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    (RESULTS_DIR / "features_ids2017.txt").write_text("\n".join(feat_cols),
                                                      encoding="utf-8")

    # grafik
    fig, ax = plt.subplots(figsize=(9, 4.2))
    tasks = s["task"].unique()
    models = s["model"].unique()
    x = np.arange(len(tasks))
    w = 0.26
    for i, m in enumerate(models):
        vals = [s[(s["task"] == t) & (s["model"] == m)]["macro_f1"].iloc[0] for t in tasks]
        ax.bar(x + (i - 1) * w, vals, w, label=m)
    ax.set_xticks(x)
    ax.set_xticklabels(["Saldiri (ikili)", "Saldiri ailesi (7)"])
    ax.set_ylabel("macro-F1")
    ax.set_ylim(0, 1.05)
    ax.set_title("CIC-IDS2017 saldiri siniflandirmasi (test)")
    ax.legend(fontsize=8)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.3f", fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "11_ids2017_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    say("figures/11_ids2017_summary.png")

    (RESULTS_DIR / "11_ids2017.txt").write_text("\n".join(REPORT), encoding="utf-8")
    print("\nrapor -> results/11_ids2017.txt")


if __name__ == "__main__":
    sys.exit(main())
