"""10 - ONNX export, dogrulama ve cikarim maliyeti olcumu.

Neden ONNX?
  Bir IDS modeli gercek agda calisacaksa, hedef ortamda PyTorch kurulu
  olmayabilir. ONNX (Open Neural Network Exchange) modeli dilden ve
  kutuphaneden bagimsiz bir formata cevirir; onnxruntime ile Python, C++,
  C#, Java ve gomulu cihazlarda calistirilabilir.

Olculenler
  1. PyTorch -> ONNX export (uc gorev icin)
  2. Sayisal dogrulama: ONNX cikisi PyTorch ile ayni mi?
  3. Gecikme: batch=1 ve batch=256, PyTorch vs ONNX Runtime
  4. Model boyutu
  5. Dinamik nicemleme (int8): boyut ve F1 kaybi

Cikti: results/10_onnx.txt, results/10_onnx.csv, figures/10_*.png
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
from sklearn.metrics import f1_score
from sklearn.preprocessing import RobustScaler

from common import FIG_DIR, RESULTS_DIR, SPLIT_DIR

warnings.filterwarnings("ignore")

MODELS_DIR = RESULTS_DIR / "onnx"
N_WARMUP = 20
N_REPEAT = 200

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


# ------------------------------------------------------------------ mimari
class CNN1D(nn.Module):
    """04_train.py ile ayni mimari; agirliklar .pt dosyasindan yuklenir."""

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
        return self.head(self.features(x.unsqueeze(1)))


# --------------------------------------------------------------- on isleme
def signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def build_xy(df, feature_cols, target, classes):
    c2i = {c: i for i, c in enumerate(classes)}
    x = signed_log(df[feature_cols].to_numpy(dtype=np.float64))
    y = np.array([c2i[v] for v in df[target]], dtype=np.int64)
    return x, y


def latency(fn, n_warmup=N_WARMUP, n_repeat=N_REPEAT):
    """Bir cagriyi n kez olcup milisaniye cinsinden istatistik dondurur."""
    for _ in range(n_warmup):
        fn()
    times = []
    for _ in range(n_repeat):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times)
    return {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def main() -> None:
    FIG_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    try:
        import onnx
        import onnxruntime as ort
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except ImportError as e:
        say(f"HATA: ONNX paketleri eksik -> {e}")
        say("Kurulum: pip install onnx onnxruntime")
        return

    say(f"onnx          : {onnx.__version__}")
    say(f"onnxruntime   : {ort.__version__}")
    say(f"torch         : {torch.__version__}")

    feature_cols = [l.strip() for l in
                    (RESULTS_DIR / "features.txt").read_text(encoding="utf-8").splitlines()
                    if l.strip()]

    tr = pd.read_parquet(SPLIT_DIR / "train.parquet", engine="fastparquet")
    te = pd.read_parquet(SPLIT_DIR / "test.parquet", engine="fastparquet")

    # scaler train'e fit (04_train.py ile ayni)
    x_raw = signed_log(tr[feature_cols].to_numpy(np.float64))
    scaler = RobustScaler().fit(x_raw)

    TASKS = [
        ("y_anon", "anonim"),
        ("y_traffic", "trafik"),
        ("y_app", "uygulama"),
    ]

    rows = []
    latency_plot = {}

    for target, tag in TASKS:
        section(f"GOREV: {tag} ({target})")
        classes = sorted(tr[target].unique())
        labels = [str(c) for c in classes]
        n_cls = len(classes)

        # veri
        xtr_raw = signed_log(tr[feature_cols].to_numpy(np.float64))
        xte_raw = signed_log(te[feature_cols].to_numpy(np.float64))
        xtr = scaler.transform(xtr_raw).astype(np.float32)
        xte = scaler.transform(xte_raw).astype(np.float32)
        _, yte = build_xy(te, feature_cols, target, classes)

        # ---------------------------------------------------------- 1. yukle
        ckpt_path = RESULTS_DIR / f"cnn_{ {'anonim':'anonim_tor_vpn','trafik':'trafik_turu','uygulama':'uygulama'}[tag] }.pt"
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = CNN1D(len(feature_cols), n_cls)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        say(f"[{tag}] PyTorch modeli yuklendi: {ckpt_path.name}")
        say(f"[{tag}] egitimde en iyi epoch: {ckpt.get('best_epoch', '?')}")

        # ---------------------------------------------------------- 2. export
        onnx_path = MODELS_DIR / f"cnn_{tag}.onnx"
        dummy = torch.zeros(1, len(feature_cols), dtype=torch.float32)
        torch.onnx.export(
            model, dummy, str(onnx_path),
            input_names=["features"], output_names=["logits"],
            dynamic_axes={"features": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=17, do_constant_folding=True,
        )
        onnx.checker.check_model(str(onnx_path))
        say(f"[{tag}] ONNX yazildi ve dogrulandi: {onnx_path.name} "
            f"({onnx_path.stat().st_size / 1024:.0f} KB)")

        # ---------------------------------------------------------- 3. dogrulama
        n_sample = min(1000, len(xte))
        rng = np.random.default_rng(42)
        idx = rng.choice(len(xte), size=n_sample, replace=False)
        x_sample = xte[idx]
        y_sample = yte[idx]

        with torch.no_grad():
            torch_out = model(torch.from_numpy(x_sample)).numpy()

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        ort_out = sess.run(None, {"features": x_sample})[0]

        max_diff = float(np.abs(torch_out - ort_out).max())
        agree = float((torch_out.argmax(1) == ort_out.argmax(1)).mean())
        say(f"[{tag}] sayisal dogrulama: max fark={max_diff:.2e}, "
            f"sinif uyumu={agree * 100:.2f} %")

        # ---------------------------------------------------------- 4. F1 (tam test seti)
        with torch.no_grad():
            f1_torch = f1_score(yte, model(torch.from_numpy(xte)).argmax(1).numpy(),
                                average="macro", zero_division=0)
        ort_full = sess.run(None, {"features": xte})[0]
        f1_onnx = f1_score(yte, ort_full.argmax(1), average="macro", zero_division=0)
        say(f"[{tag}] macro-F1 (tam test): PyTorch={f1_torch:.4f} "
            f"ONNX={f1_onnx:.4f}")

        # ---------------------------------------------------------- 5. gecikme
        single = xte[:1]
        batch = xte[:256]
        t_single = torch.from_numpy(single)
        t_batch = torch.from_numpy(batch)

        lat = {}
        with torch.no_grad():
            lat["torch_b1"] = latency(lambda: model(t_single))
            lat["torch_b256"] = latency(lambda: model(t_batch))
        lat["onnx_b1"] = latency(lambda: sess.run(None, {"features": single}))
        lat["onnx_b256"] = latency(lambda: sess.run(None, {"features": batch}))

        say(f"[{tag}] gecikme (ms, medyan):")
        for k, v in lat.items():
            say(f"        {k:<14} medyan={v['median']:8.3f}  p95={v['p95']:8.3f}")
        latency_plot[tag] = lat

        # ---------------------------------------------------------- 6. nicemleme
        q_path = MODELS_DIR / f"cnn_{tag}_int8.onnx"
        try:
            quantize_dynamic(str(onnx_path), str(q_path),
                             weight_type=QuantType.QUInt8)
            q_size = q_path.stat().st_size / 1024
            q_sess = ort.InferenceSession(str(q_path),
                                          providers=["CPUExecutionProvider"])
            q_out = q_sess.run(None, {"features": x_sample})[0]
            q_f1 = f1_score(y_sample, q_out.argmax(1),
                            average="macro", zero_division=0)
            q_agree = float((torch_out.argmax(1) == q_out.argmax(1)).mean())
            lat_q = latency(lambda: q_sess.run(None, {"features": single}))
            say(f"[{tag}] int8 nicemleme: {q_size:.0f} KB, "
                f"F1={q_f1:.4f} (ornek uzerinde), "
                f"PyTorch uyumu={q_agree * 100:.1f} %, "
                f"tek ornek medyan={lat_q['median']:.3f} ms")
        except Exception as e:
            say(f"[{tag}] nicemleme atlandi: {e}")
            q_size, q_f1, q_agree, lat_q = None, None, None, None

        rows.append({
            "gorev": tag,
            "sinif": n_cls,
            "torch_kb": (RESULTS_DIR / f"cnn_{ {'anonim':'anonim_tor_vpn','trafik':'trafik_turu','uygulama':'uygulama'}[tag] }.pt").stat().st_size / 1024,
            "onnx_kb": onnx_path.stat().st_size / 1024,
            "int8_kb": q_size,
            "max_fark": max_diff,
            "sinif_uyumu": agree,
            "f1_torch": f1_torch,
            "f1_onnx": f1_onnx,
            "f1_int8": q_f1,
            "int8_uyum": q_agree,
            "torch_b1_ms": lat["torch_b1"]["median"],
            "onnx_b1_ms": lat["onnx_b1"]["median"],
            "int8_b1_ms": lat_q["median"] if lat_q else None,
            "torch_b256_ms": lat["torch_b256"]["median"],
            "onnx_b256_ms": lat["onnx_b256"]["median"],
        })

    # ------------------------------------------------------------ ozet
    section("OZET")
    df = pd.DataFrame(rows)
    for _, r in df.iterrows():
        say(f"{r['gorev']:<10} boyut .pt={r['torch_kb']:.0f} KB "
            f"onnx={r['onnx_kb']:.0f} KB int8={r['int8_kb'] or 0:.0f} KB | "
            f"F1 torch={r['f1_torch']:.4f} onnx={r['f1_onnx']:.4f} "
            f"int8={r['f1_int8'] if pd.notna(r['f1_int8']) else float('nan'):.4f} | "
            f"b1 torch={r['torch_b1_ms']:.2f} ms onnx={r['onnx_b1_ms']:.2f} ms")

    hizlanma = (df["torch_b1_ms"] / df["onnx_b1_ms"]).round(2)
    say("")
    say("ONNX / PyTorch hiz orani (tek ornek): " +
        ", ".join(f"{g}={v}x" for g, v in zip(df["gorev"], hizlanma)))

    # ------------------------------------------------------------ grafik
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    # boyut
    x = np.arange(len(df))
    w = 0.27
    axes[0].bar(x - w, df["torch_kb"], w, label="PyTorch (.pt)")
    axes[0].bar(x, df["onnx_kb"], w, label="ONNX")
    axes[0].bar(x + w, df["int8_kb"].fillna(0), w, label="ONNX int8")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df["gorev"])
    axes[0].set_ylabel("model boyutu (KB)")
    axes[0].set_title("Model boyutu")
    axes[0].legend(fontsize=8)

    # gecikme (tek ornek)
    axes[1].bar(x - w, df["torch_b1_ms"], w, label="PyTorch")
    axes[1].bar(x, df["onnx_b1_ms"], w, label="ONNX")
    axes[1].bar(x + w, df["int8_b1_ms"].fillna(0), w, label="ONNX int8")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df["gorev"])
    axes[1].set_ylabel("gecikme (ms, medyan)")
    axes[1].set_title("Tek ornek cikarim gecikmesi")
    axes[1].legend(fontsize=8)

    # F1 karsilastirma
    axes[2].bar(x - w / 2, df["f1_torch"], w, label="PyTorch")
    axes[2].bar(x + w / 2, df["f1_onnx"], w, label="ONNX")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(df["gorev"])
    axes[2].set_ylabel("macro-F1")
    axes[2].set_ylim(0, 1)
    axes[2].set_title("Dogrusallik kontrolu (ilk 1000 test)")
    axes[2].legend(fontsize=8)
    for cont in axes[2].containers:
        axes[2].bar_label(cont, fmt="%.3f", fontsize=7)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "10_onnx_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    say("figures/10_onnx_comparison.png")

    df.to_csv(RESULTS_DIR / "10_onnx.csv", index=False)
    (RESULTS_DIR / "10_onnx.txt").write_text("\n".join(REPORT), encoding="utf-8")
    print("\nrapor -> results/10_onnx.txt")


if __name__ == "__main__":
    sys.exit(main())
