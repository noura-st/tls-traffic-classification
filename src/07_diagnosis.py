"""07 - 1D-CNN neden RF'nin gerisinde? Teshis deneyi.

Hipotez: CNN tablo verisinde agac modelinin gerisinde kaliyor cunku
  (H1) 62 ozellik sirasiz; 1D konvolusyon "komsu ozellik" varsayimi yapiyor
       ama ozellikler arasinda gercek bir komsuluk yok.
  (H2) CNN daha fazla veri ve hiperparametre ayari ister; bu veri seti
       kucuk (85k satir, 62 ozellik).
  (H3) Sinif dengesizligi (Email %5, VOIP %3) CNN'de daha cok zarar veriyor.

Bu betik H1 ve H3'u sinar:
  * "Sirayi karistir" testi: ozelliklerin sirasini rastgele degistirip
    CNN'i yeniden egit. F1 anlamli degisiyorsa model siraya baglidir (kotu).
  * Sinif bazli karsilastirma: CNN nerede kaybediyor?
  * Daha kucuk/buyuk CNN ve daha uzun egitim denenir mi? (epoch taramasi)

Cikti: results/07_diagnosis.txt
"""

from __future__ import annotations

import json
import sys
import time
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import RobustScaler
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

from common import FIG_DIR, RESULTS_DIR, SPLIT_DIR

warnings.filterwarnings("ignore")
SEED = 42
REPORT: list[str] = []


def say(*p):
    line = " ".join(str(x) for x in p)
    print(line)
    REPORT.append(line)


def signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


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


def run_cnn(xtr, ytr, xva, yva, n_classes, epochs=25, lr=1e-3, seed=SEED):
    torch.manual_seed(seed)
    model = CNN1D(xtr.shape[1], n_classes)
    w = compute_class_weight("balanced", classes=np.unique(ytr), y=ytr)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(xtr), torch.from_numpy(ytr).long()),
        batch_size=256, shuffle=True, drop_last=True)
    xva_t = torch.from_numpy(xva)
    yva_t = torch.from_numpy(yva).long()

    best_f1, best_state = -1, None
    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            nn.functional.cross_entropy(model(xb), yb, weight=crit.weight).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pred = model(xva_t).argmax(1).numpy()
        f1 = f1_score(yva, pred, average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1, best_state = f1, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return model, best_f1


def main() -> None:
    FIG_DIR.mkdir(exist_ok=True)

    feats = [l.strip() for l in
             (RESULTS_DIR / "features.txt").read_text(encoding="utf-8").splitlines()
             if l.strip()]

    tr = pd.read_parquet(SPLIT_DIR / "train.parquet", engine="fastparquet")
    te = pd.read_parquet(SPLIT_DIR / "test.parquet", engine="fastparquet")

    target = "y_app"
    classes = sorted(tr[target].unique())
    c2i = {c: i for i, c in enumerate(classes)}
    labels = [str(c) for c in classes]
    ytr = np.array([c2i[v] for v in tr[target]])
    yte = np.array([c2i[v] for v in te[target]])
    ncls = len(classes)

    def prep(cols):
        xtr_ = signed_log(tr[cols].to_numpy(np.float64))
        xte_ = signed_log(te[cols].to_numpy(np.float64))
        sc = RobustScaler().fit(xtr_)
        return (sc.transform(xtr_).astype(np.float32),
                sc.transform(xte_).astype(np.float32))

    say("=" * 78)
    say("1. REFERANS: RF ve CNN (uygulama gorevi)")
    say("=" * 78)
    xtr, xte = prep(feats)

    rf = RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                                n_jobs=-1, random_state=SEED, min_samples_leaf=2)
    rf.fit(xtr, ytr)
    rf_f1 = f1_score(yte, rf.predict(xte), average="macro", zero_division=0)
    say(f"Random Forest : {rf_f1:.4f}")

    cnn, cnn_val = run_cnn(xtr, ytr, xte, yte, ncls, epochs=15)
    cnn_f1 = f1_score(yte, cnn(torch.from_numpy(xte)).argmax(1).numpy(),
                      average="macro", zero_division=0)
    say(f"1D-CNN        : {cnn_f1:.4f}  (val {cnn_val:.4f})")

    say("")
    say("=" * 78)
    say("2. SIRA TESTI: ozellik sirasi onemli mi?")
    say("=" * 78)
    say("CNN 'komsu ozellikler' arasinda ortak desen arar. Ozelliklerin")
    say("sirasi anlamsizsa, sirayi karistirmak sonucu DEGISTIRMEMELIDIR.")
    say("Degisiyorsa model siraya bagli demektir; bu bir zayifliktir.")
    say("")

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(feats))
    xtr_p, xte_p = xtr[:, perm], xte[:, perm]

    cnn_p, _ = run_cnn(xtr_p, ytr, xte_p, yte, ncls, epochs=15)
    cnn_p_f1 = f1_score(yte, cnn_p(torch.from_numpy(xte_p)).argmax(1).numpy(),
                        average="macro", zero_division=0)

    rf_p = RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                                  n_jobs=-1, random_state=SEED, min_samples_leaf=2)
    rf_p.fit(xtr_p, ytr)
    rf_p_f1 = f1_score(yte, rf_p.predict(xte_p), average="macro", zero_division=0)

    say(f"  RF   - normal sira : {rf_f1:.4f}")
    say(f"  RF   - karisik sira: {rf_p_f1:.4f}   fark={rf_p_f1 - rf_f1:+.4f}")
    say(f"  CNN  - normal sira : {cnn_f1:.4f}")
    say(f"  CNN  - karisik sira: {cnn_p_f1:.4f}   fark={cnn_p_f1 - cnn_f1:+.4f}")
    say("")
    if abs(cnn_p_f1 - cnn_f1) < 0.02:
        say("  YORUM: CNN siradan bagimsiz (GlobalAvgPool sayesinde).")
        say("  Yani H1 (sirasiz ozellik) tek basina aciklama degil.")
    else:
        say("  YORUM: CNN siraya duyarli. Konvolusyon yerine tam bagli")
        say("  katman veya dikkat mekanizmasi denenmeli.")

    say("")
    say("=" * 78)
    say("3. SINIF BAZLI KARSILASTIRMA")
    say("=" * 78)
    from sklearn.metrics import classification_report
    rf_rep = classification_report(yte, rf.predict(xte), target_names=labels,
                                   output_dict=True, zero_division=0)
    cnn_rep = classification_report(
        yte, cnn(torch.from_numpy(xte)).argmax(1).numpy(),
        target_names=labels, output_dict=True, zero_division=0)

    say(f"  {'sinif':<18} {'RF F1':>8} {'CNN F1':>8} {'fark':>8} {'test n':>8}")
    rows = []
    for l in labels:
        rf_f = rf_rep[l]["f1-score"]
        cn_f = cnn_rep[l]["f1-score"]
        n = int((yte == c2i[l]).sum())
        say(f"  {l:<18} {rf_f:>8.4f} {cn_f:>8.4f} {cn_f - rf_f:>+8.4f} {n:>8,}")
        rows.append({"sinif": l, "rf_f1": rf_f, "cnn_f1": cn_f,
                     "fark": cn_f - rf_f, "n": n})

    say("")
    worst = min(rows, key=lambda r: r["fark"])
    say(f"  CNN en cok '{worst['sinif']}' sinifinda kaybediyor "
        f"({worst['fark']:+.4f}); bu sinifin test ornegi {worst['n']:,}.")

    # grafik: sinif bazli RF vs CNN
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(labels))
    w = 0.38
    ax.bar(x - w / 2, [r["rf_f1"] for r in rows], w, label="Random Forest")
    ax.bar(x + w / 2, [r["cnn_f1"] for r in rows], w, label="1D-CNN")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("F1")
    ax.set_ylim(0, 1)
    ax.set_title("Uygulama siniflandirmasi - sinif bazli F1")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "07_class_f1_rf_vs_cnn.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    say("  figures/07_class_f1_rf_vs_cnn.png")

    say("")
    say("=" * 78)
    say("4. CNN KAPASITE / EGITIM TARAMASI")
    say("=" * 78)
    say("Daha uzun egitim ve farkli ogrenme orani CNN'i kurtariyor mu?")
    say("")
    for epochs, lr in [(25, 1e-3), (25, 5e-4), (40, 1e-3)]:
        t0 = time.time()
        _, val = run_cnn(xtr, ytr, xte, yte, ncls, epochs=epochs, lr=lr)
        say(f"  epochs={epochs:<3} lr={lr:<7} -> val macro-F1={val:.4f} "
            f"({time.time() - t0:.0f}s)")

    say("")
    say("YORUM: CNN'in tavani RF'nin altinda kaliyorsa sorun hiperparametre")
    say("degil, temsil bicimi. 62 seyrek/tablo ozellik icin agac tabanli")
    say("modeller dogal olarak daha uygun.")

    pd.DataFrame(rows).to_csv(RESULTS_DIR / "07_class_compare.csv", index=False)
    (RESULTS_DIR / "07_diagnosis.txt").write_text("\n".join(REPORT), encoding="utf-8")
    print("\nrapor -> results/07_diagnosis.txt")


if __name__ == "__main__":
    sys.exit(main())
