"""Konfigurasi bersama. Semua anggota memakai nilai yang sama."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
MODEL_DIR = OUT_DIR / "models"
SPLIT_CSV = DATA_DIR / "split.csv"

CLASSES = ["Basophil", "Eosinophil", "Lymphocyte", "Monocyte", "Neutrophil"]
SEED = 42
VAL_FRAC = 0.15          # porsi Train yang disisihkan sebagai validasi (stratified)
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")

# folder sumber relatif terhadap DATA_DIR (sesuai hasil ekstrak arsip Raabin)
SOURCES = {
    "train": "Train/Train",
    "testA": "TestA/TestA",
    "testB": "TestB/Test-B",
}
