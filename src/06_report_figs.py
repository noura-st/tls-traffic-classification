"""06 - Ozet grafikler ve tablolar.

04_metrics.csv ve 05_ablation.csv dosyalarini okur, rapora girecek
karsilastirma grafiklerini ve markdown tablosunu uretir.
Sayi uretmez; yalnizca var olan sonuclari gorsellestirir.
"""

from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FIG_DIR, RESULTS_DIR

TASK_TR = {
    "anonim_tor_vpn": "Anonim (Tor/VPN)",
    "trafik_turu": "Trafik turu (4)",
    "uygulama": "Uygulama (8)",
}
MODEL_TR = {
    "LogisticRegression": "Lojistik Reg.",
    "RandomForest": "Random Forest",
    "1D-CNN": "1D-CNN",
}


def main() -> None:
    FIG_DIR.mkdir(exist_ok=True)

    m = pd.read_csv(RESULTS_DIR / "04_metrics.csv")
    m["task_tr"] = m["task"].map(TASK_TR)
    m["model_tr"] = m["model"].map(MODEL_TR)

    tasks = [t for t in TASK_TR.values() if t in set(m["task_tr"])]
    models = [x for x in MODEL_TR.values() if x in set(m["model_tr"])]

    # ---------------------------------------------------- ana karsilastirma
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

    pivot = m.pivot(index="model_tr", columns="task_tr", values="macro_f1")
    pivot = pivot.reindex(index=models, columns=tasks)
    pivot.plot.bar(ax=axes[0], rot=15, width=0.8)
    axes[0].set_title("Test macro-F1 (yuksek = iyi)")
    axes[0].set_ylabel("macro-F1")
    axes[0].set_ylim(0, 1.05)
    axes[0].legend(fontsize=7, loc="lower right")
    axes[0].set_xlabel("")
    for cont in axes[0].containers:
        axes[0].bar_label(cont, fmt="%.3f", fontsize=6, padding=1)

    pivot_mcc = m.pivot(index="model_tr", columns="task_tr", values="mcc")
    pivot_mcc = pivot_mcc.reindex(index=models, columns=tasks)
    pivot_mcc.plot.bar(ax=axes[1], rot=15, width=0.8)
    axes[1].set_title("Test MCC (dengesizlikte daha guvenilir)")
    axes[1].set_ylabel("MCC")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend(fontsize=7, loc="lower right")
    axes[1].set_xlabel("")
    for cont in axes[1].containers:
        axes[1].bar_label(cont, fmt="%.3f", fontsize=6, padding=1)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "06_model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("figures/06_model_comparison.png")

    # -------------------------------------------------- anonim gorev detay
    anon = m[m["task"] == "anonim_tor_vpn"]
    if len(anon):
        fig, ax = plt.subplots(figsize=(9, 4))
        x = np.arange(len(anon))
        w = 0.2
        metrics = [("accuracy", "accuracy"), ("balanced_acc", "balanced acc"),
                   ("macro_f1", "macro-F1"), ("mcc", "MCC")]
        for i, (col, lab) in enumerate(metrics):
            ax.bar(x + (i - 1.5) * w, anon[col], w, label=lab)
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_TR.get(v, v) for v in anon["model"]])
        ax.set_ylim(0, 1.05)
        ax.set_title("Anonimlesterme tespiti - tum metrikler")
        ax.legend(fontsize=8, ncol=4)
        for cont in ax.containers:
            ax.bar_label(cont, fmt="%.2f", fontsize=6, padding=1)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "06_anon_metrics.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("figures/06_anon_metrics.png")

    # ------------------------------------------------------- sinif recall
    anon_cnn = anon[anon["model"] == "1D-CNN"]
    if len(anon_cnn):
        import json
        details = json.loads((RESULTS_DIR / "04_details.json").read_text(encoding="utf-8"))
        for task_key in ["trafik_turu", "uygulama"]:
            sub = [d for d in details if d["task"] == task_key and d["model"] == "1D-CNN"]
            if not sub:
                continue
            rec = sub[0]["per_class_recall"]
            fig, ax = plt.subplots(figsize=(9, 4))
            names = list(rec.keys())
            vals = list(rec.values())
            colors = ["#c0603a" if v < 0.6 else "#3b6ea5" for v in vals]
            ax.bar(names, vals, color=colors)
            ax.set_ylim(0, 1.05)
            ax.set_ylabel("recall")
            ax.set_title(f"1D-CNN sinif bazli recall - {TASK_TR.get(task_key, task_key)}")
            ax.axhline(0.8, ls="--", lw=1, color="gray")
            for i, v in enumerate(vals):
                ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
            ax.tick_params(axis="x", rotation=30)
            fig.tight_layout()
            fig.savefig(FIG_DIR / f"06_recall_{task_key}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"figures/06_recall_{task_key}.png")

    # ------------------------------------------------------ markdown tablo
    lines = ["| Model | Gorev | Accuracy | Balanced acc | macro-F1 | MCC |",
             "|---|---|---|---|---|---|"]
    for _, r in m.sort_values(["task", "model"]).iterrows():
        lines.append(
            f"| {MODEL_TR.get(r['model'], r['model'])} | "
            f"{TASK_TR.get(r['task'], r['task'])} | "
            f"{r['accuracy']:.4f} | {r['balanced_acc']:.4f} | "
            f"{r['macro_f1']:.4f} | {r['mcc']:.4f} |"
        )
    out = RESULTS_DIR / "06_table.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"results/06_table.md")

    print()
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
