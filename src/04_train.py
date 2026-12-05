"""04 - On isleme + baseline modeller + 1D-CNN.

Tasarim kararlari
-----------------
On isleme
  * Isaretli log: sign(x) * log1p(|x|)
      Ag ozellikleri agir kuyruklu (akis suresi 0..120M, bayt/s 0..inf).
      Log olmadan CNN'in ilk katmani sadece en buyuk degerleri gorur.
      Bazi ozellikler negatif olabiliyor (FWD Init Win Bytes = -1),
      bu yuzden duz log1p degil isaretli log kullaniyoruz.
  * RobustScaler (medyan/IQR)
      Aykiri degere log'dan sonra da dayanikli; StandardScaler
      ortalamaya, MinMaxScaler uclara duyarli.
  * Scaler SADECE train'e fit edilir. val/test sadece transform.
      Aksi halde test bilgisi egitime sizar (data leakage).

Sinif dengesizligi
  * Sinif agirligi = n / (k * n_c)  (sklearn 'balanced')
  * Boylece Tor gibi %1'lik sinif ezilmez.

Modeller
  1. Logistic Regression  - dogrusal alt sinir
  2. Random Forest        - agac tabanli guclu baseline
  3. 1D-CNN               - onerilen yontem

1D-CNN mimarisi
  Ozellik vektoru (62,) -> (62, 1) tek kanalli "sinyal" gibi islenir.
  Conv1D(1->64,k3) - BN - ReLU
  Conv1D(64->128,k3) - BN - ReLU - MaxPool(2)
  Conv1D(128->128,k3) - BN - ReLU
  GlobalAvgPool -> Dropout(0.3) -> Linear(128->sinif)
  GlobalAvgPool: konumdan bagimsiz ozet; 62 ozelligin sirasi anlamli
  olmadigi icin tam bagli katmana gore daha az parametre ve daha iyi
  genelleme saglar.

Degerlendirme
  macro-F1 birincil olcut (sinif dengesizliginde accuracy yaniltir),
  ayrica balanced accuracy, MCC, sinif bazli recall ve karisiklik matrisi.
"""

from __future__ import annotations

import json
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
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
)
from sklearn.preprocessing import RobustScaler
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

from common import FIG_DIR, RESULTS_DIR, SPLIT_DIR

warnings.filterwarnings("ignore")

SEED = 42
BATCH = 256
MAX_EPOCHS = 40
PATIENCE = 8
LR = 1e-3
WEIGHT_DECAY = 1e-4

torch.manual_seed(SEED)
np.random.seed(SEED)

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


# ------------------------------------------------------------------ on isleme
def signed_log(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def build_features(train: pd.DataFrame, others: dict[str, pd.DataFrame],
                   feature_cols: list[str]):
    """Isaretli log + RobustScaler. Scaler sadece train'e fit edilir."""
    xtr = signed_log(train[feature_cols].to_numpy(dtype=np.float64))
    scaler = RobustScaler()
    xtr = scaler.fit_transform(xtr)
    out = {"train": xtr.astype(np.float32)}
    for name, df in others.items():
        xo = signed_log(df[feature_cols].to_numpy(dtype=np.float64))
        out[name] = scaler.transform(xo).astype(np.float32)
    return out


# --------------------------------------------------------------------- CNN
class CNN1D(nn.Module):
    def __init__(self, n_features: int, n_classes: int, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        # x: (batch, n_features) -> (batch, 1, n_features)
        return self.head(self.features(x.unsqueeze(1)))


def train_cnn(xtr, ytr, xva, yva, n_classes: int, tag: str):
    device = torch.device("cpu")
    model = CNN1D(xtr.shape[1], n_classes).to(device)

    weights = compute_class_weight("balanced", classes=np.unique(ytr), y=ytr)
    class_w = torch.tensor(weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_w)
    optim = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(xtr), torch.from_numpy(ytr).long()),
        batch_size=BATCH, shuffle=True, drop_last=True,
    )
    xva_t = torch.from_numpy(xva).to(device)
    yva_t = torch.from_numpy(yva).long()

    best_f1, best_state, best_epoch, bad = -1.0, None, 0, 0
    history = []

    for epoch in range(1, MAX_EPOCHS + 1):
        t0 = time.time()
        model.train()
        total_loss = 0.0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optim.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optim.step()
            total_loss += loss.item() * len(xb)
        tr_loss = total_loss / len(tr_loader.dataset)

        model.eval()
        with torch.no_grad():
            logits = model(xva_t)
            pred = logits.argmax(1).cpu().numpy()
        va_f1 = f1_score(yva, pred, average="macro", zero_division=0)
        va_acc = accuracy_score(yva, pred)
        history.append({"epoch": epoch, "train_loss": tr_loss,
                        "val_macro_f1": va_f1, "val_acc": va_acc})

        mark = ""
        if va_f1 > best_f1:
            best_f1, best_epoch, bad = va_f1, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            mark = " *"
        else:
            bad += 1
        say(f"  [{tag}] epoch {epoch:>2}  loss={tr_loss:.4f}  "
            f"val_f1={va_f1:.4f}  val_acc={va_acc:.4f}  "
            f"({time.time() - t0:.1f}s){mark}")
        if bad >= PATIENCE:
            say(f"  [{tag}] erken durdurma (patience={PATIENCE})")
            break

    model.load_state_dict(best_state)
    model.eval()
    say(f"  [{tag}] en iyi epoch={best_epoch}  val_macro_f1={best_f1:.4f}")
    return model, pd.DataFrame(history), best_epoch


# --------------------------------------------------------------- degerlendirme
def evaluate(y_true, y_pred, labels: list[str], name: str) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=range(len(labels)))
    row = {
        "model": name.split("|")[0],
        "task": name.split("|")[1],
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
    }
    rep = classification_report(y_true, y_pred, target_names=labels,
                                output_dict=True, zero_division=0)
    row["per_class_recall"] = {l: rep[l]["recall"] for l in labels}
    row["per_class_f1"] = {l: rep[l]["f1-score"] for l in labels}
    row["confusion"] = cm.tolist()
    return row


def plot_cm(cm: np.ndarray, labels: list[str], title: str, path: Path):
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 0.8), max(5, len(labels) * 0.7)))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("tahmin")
    ax.set_ylabel("gercek")
    ax.set_title(title, fontsize=10)
    thresh = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > thresh else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------- ana akis
def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)

    feature_cols = [l.strip() for l in
                    (RESULTS_DIR / "features.txt").read_text(encoding="utf-8").splitlines()
                    if l.strip()]

    section("1. VERI YUKLEME")
    tr = pd.read_parquet(SPLIT_DIR / "train.parquet", engine="fastparquet")
    va = pd.read_parquet(SPLIT_DIR / "val.parquet", engine="fastparquet")
    te = pd.read_parquet(SPLIT_DIR / "test.parquet", engine="fastparquet")
    say(f"train {tr.shape}  val {va.shape}  test {te.shape}")
    say(f"ozellik sayisi: {len(feature_cols)}")

    section("2. ON ISLEME")
    say("adim 1: isaretli log  x -> sign(x)*log1p(|x|)")
    say("adim 2: RobustScaler (medyan/IQR), SADECE train'e fit")
    arr = build_features(tr, {"val": va, "test": te}, feature_cols)
    xtr, xva, xte = arr["train"], arr["val"], arr["test"]
    say(f"train {xtr.shape}  val {xva.shape}  test {xte.shape}")
    say(f"train min/max: {xtr.min():.3f} / {xtr.max():.3f}")
    say(f"train ortalama/std: {xtr.mean():.4f} / {xtr.std():.4f}")

    TASKS = [
        ("y_anon", "anonim_tor_vpn", None),
        ("y_traffic", "trafik_turu", None),
        ("y_app", "uygulama", None),
    ]

    all_rows = []
    histories = {}

    for target, tag, _ in TASKS:
        section(f"3. GOREV: {target} ({tag})")

        # sinif listesi; val/test'te gorunmeyen sinif olabilir diye train bazli
        classes = sorted(tr[target].unique())
        cls_to_idx = {c: i for i, c in enumerate(classes)}
        labels = [str(c) for c in classes]
        ytr = np.array([cls_to_idx[v] for v in tr[target]], dtype=np.int64)
        yva = np.array([cls_to_idx[v] for v in va[target]], dtype=np.int64)
        yte = np.array([cls_to_idx[v] for v in te[target]], dtype=np.int64)
        n_classes = len(classes)

        say(f"siniflar ({n_classes}): {labels}")
        say("train dagilimi: " + ", ".join(
            f"{c}={int((ytr == i).sum()):,}" for i, c in enumerate(classes)))

        # ------------------------------------------------------ LR
        t0 = time.time()
        lr = LogisticRegression(max_iter=2000, class_weight="balanced", n_jobs=-1)
        lr.fit(xtr, ytr)
        say(f"[LR] egitildi ({time.time() - t0:.1f}s)")

        # ------------------------------------------------------ RF
        t0 = time.time()
        rf = RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                                    n_jobs=-1, random_state=SEED, min_samples_leaf=2)
        rf.fit(xtr, ytr)
        say(f"[RF] egitildi ({time.time() - t0:.1f}s)")

        # ------------------------------------------------------ CNN
        cnn, hist, best_ep = train_cnn(xtr, ytr, xva, yva, n_classes, tag)
        histories[tag] = hist

        # ------------------------------------------------------ test
        preds = {
            "LogisticRegression": lr.predict(xte),
            "RandomForest": rf.predict(xte),
            "1D-CNN": cnn(torch.from_numpy(xte)).argmax(1).numpy(),
        }
        # val tahminleri de kaydedilsin (model secimi icin)
        val_preds = {
            "LogisticRegression": lr.predict(xva),
            "RandomForest": rf.predict(xva),
            "1D-CNN": cnn(torch.from_numpy(xva)).argmax(1).numpy(),
        }

        for name, yp in preds.items():
            row = evaluate(yte, yp, labels, f"{name}|{tag}")
            row["target"] = target
            row["val_macro_f1"] = f1_score(yva, val_preds[name],
                                           average="macro", zero_division=0)
            all_rows.append(row)

            say("")
            say(f"-- {name} (TEST) --")
            say(f"  accuracy     : {row['accuracy']:.4f}")
            say(f"  balanced_acc : {row['balanced_acc']:.4f}")
            say(f"  macro-F1     : {row['macro_f1']:.4f}")
            say(f"  MCC          : {row['mcc']:.4f}")
            say("  sinif bazli recall:")
            for l in labels:
                say(f"    {l:<18} {row['per_class_recall'][l]:.4f}")

            cm = np.array(row["confusion"])
            plot_cm(cm, labels, f"{tag} - {name} (test)\nmacro-F1={row['macro_f1']:.3f}",
                    FIG_DIR / f"04_cm_{tag}_{name}.png")

            # modeli ileride tekrar kullanmak icin kaydet
            if name == "1D-CNN":
                torch.save({"state_dict": cnn.state_dict(),
                            "n_features": len(feature_cols),
                            "classes": labels,
                            "best_epoch": best_ep},
                           RESULTS_DIR / f"cnn_{tag}.pt")
            elif name == "RandomForest":
                import joblib
                joblib.dump(rf, RESULTS_DIR / f"rf_{tag}.joblib")
            else:
                import joblib
                joblib.dump(lr, RESULTS_DIR / f"lr_{tag}.joblib")

    # --------------------------------------------------------------- ozet
    section("4. OZET TABLO (TEST, macro-F1)")
    summary = pd.DataFrame([{k: v for k, v in r.items()
                             if k not in ("per_class_recall", "per_class_f1", "confusion")}
                            for r in all_rows])
    pivot = summary.pivot(index="model", columns="task", values="macro_f1")
    for idx, row in pivot.iterrows():
        say(f"  {idx:<20} " + "  ".join(f"{c}={row[c]:.4f}" for c in pivot.columns))

    say("")
    say("ayrintili tablo:")
    for _, r in summary.iterrows():
        say(f"  {r['model']:<20} {r['task']:<16} acc={r['accuracy']:.4f} "
            f"bal_acc={r['balanced_acc']:.4f} macroF1={r['macro_f1']:.4f} "
            f"weightedF1={r['weighted_f1']:.4f} MCC={r['mcc']:.4f}")

    pd.DataFrame([{k: v for k, v in r.items()
                   if k not in ("per_class_recall", "per_class_f1", "confusion")}
                  for r in all_rows]).to_csv(RESULTS_DIR / "04_metrics.csv", index=False)
    with open(RESULTS_DIR / "04_details.json", "w", encoding="utf-8") as f:
        json.dump(all_rows, f, ensure_ascii=False, indent=2)

    # egitim egrileri
    for tag, hist in histories.items():
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(hist["epoch"], hist["train_loss"], label="train loss", color="#c0603a")
        ax2 = ax.twinx()
        ax2.plot(hist["epoch"], hist["val_macro_f1"], label="val macro-F1", color="#3b6ea5")
        ax.set_xlabel("epoch")
        ax.set_ylabel("train loss", color="#c0603a")
        ax2.set_ylabel("val macro-F1", color="#3b6ea5")
        ax.set_title(f"1D-CNN egitim egrisi - {tag}")
        fig.tight_layout()
        fig.savefig(FIG_DIR / f"04_curve_{tag}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    (RESULTS_DIR / "04_train.txt").write_text("\n".join(REPORT), encoding="utf-8")
    print("\nrapor -> results/04_train.txt")


if __name__ == "__main__":
    sys.exit(main())
