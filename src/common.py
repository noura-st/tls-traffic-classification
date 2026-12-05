"""Ortak sabitler ve yardimci fonksiyonlar.

Bu modul, projedeki butun betiklerin ayni tanimlari kullanmasini saglar:
etiket isimleri, kimlik/sizinti sutunlari, TLS portlari, dosya yollari.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------- yollar
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"

RAW_CSV = DATA_DIR / "Darknet.csv"
CLEAN_PARQUET = DATA_DIR / "clean.parquet"
SPLIT_DIR = DATA_DIR / "splits"

# ------------------------------------------------------------- etiketler
# 1. katman: trafik turu (gizlilik ekseni)
TRAFFIC_COL = "Label"
# 2. katman: uygulama ailesi
APP_COL = "Label.1"

# Veri setinde ayni sinif farkli yazimlarla geciyor (AUDIO-STREAMING,
# Video-streaming, File-transfer). Hepsini tek yazima indirgeriz.
APP_CANON = {
    "browsing": "Browsing",
    "chat": "Chat",
    "email": "Email",
    "p2p": "P2P",
    "file-transfer": "File-Transfer",
    "audio-streaming": "Audio-Streaming",
    "video-streaming": "Video-Streaming",
    "voip": "VOIP",
}

# ------------------------------------------------- kimlik / sizinti
# Bu sutunlar akisin "kimligini" tasir, trafik davranisini degil.
# Model bunlari gorurse ezberler, yeni agda coker -> ana deneyden cikarilir.
ID_COLS = ["Flow ID", "Src IP", "Dst IP", "Timestamp", "Src Port"]

# Ana deneyde kullanilmayan, sadece ablation'da gosterilecek sutun.
ABLATION_COLS = ["Dst Port"]

# --------------------------------------------------------------- TLS
# TLS/SSL kullanan standart sunucu portlari (+ Tor'un TLS tasiyan OR portlari).
TLS_PORTS = {
    443,    # HTTPS
    465,    # SMTPS
    563,    # NNTPS
    636,    # LDAPS
    853,    # DNS over TLS
    989, 990,   # FTPS (veri / kontrol)
    992,    # TelnetS
    993,    # IMAPS
    994,    # IRCS
    995,    # POP3S
    8443,   # HTTPS alternatif
    9001, 9030,  # Tor relay (TLS)
}


def normalize_app(series: pd.Series) -> pd.Series:
    """Uygulama etiketlerini tek yazima indirger."""
    key = series.astype(str).str.strip().str.lower()
    out = key.map(APP_CANON)
    if out.isna().any():
        bad = sorted(series[out.isna()].unique())
        raise ValueError(f"Taninmayan uygulama etiketi: {bad}")
    return out


def load_raw() -> pd.DataFrame:
    """Ham CSV'yi okur. Dosya BOM ile basliyor, utf-8-sig sart."""
    df = pd.read_csv(RAW_CSV, encoding="utf-8-sig", low_memory=False)
    df.columns = [c.strip().lstrip("\ufeff") for c in df.columns]
    return df


def human_int(n: int) -> str:
    return f"{n:,}".replace(",", ".")
