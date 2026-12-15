"""Mengukur efisiensi komputasi SVM vs MobileNetV2 di CPU.

Pakai:  python -m src.ukur_waktu app/contoh   (folder berisi citra .jpg)
Butuh:  outputs/models/svm.joblib dan outputs/models/mobilenetv2.keras
Hasil:  median waktu per citra (satu citra per prediksi), ukuran berkas, jumlah parameter.
"""
import os, sys, time, statistics
from pathlib import Path
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")      # paksa CPU agar adil
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import joblib
import numpy as np
import pandas as pd
from src import pipeline as P
from src import fitur as F

MODEL = Path("outputs/models")


def median_ms(fungsi, data, ulang=1):
    t = []
    for x in data:
        for _ in range(ulang):
            a = time.perf_counter(); fungsi(x); t.append((time.perf_counter() - a) * 1000)
    return statistics.median(t)


def main(folder):
    paths = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    if not paths:
        sys.exit(f"tidak ada citra di {folder}")
    citra = [P.baca_rgb(p) for p in paths]
    print(f"{len(citra)} citra dari {folder}\n")

    svm = joblib.load(MODEL / "svm.joblib")
    m, kolom = svm["model"], svm["kolom"]
    F.ekstrak(citra[0])                                    # pemanasan
    fitur = [F.ekstrak(c)[0] for c in citra]
    X = [pd.DataFrame([f])[kolom].fillna(0) for f in fitur]
    t_fitur = median_ms(lambda c: F.ekstrak(c), citra)
    t_pred = median_ms(lambda x: m.predict(x), X, ulang=3)
    ukuran_svm = (MODEL / "svm.joblib").stat().st_size / 2**20
    n_sv = int(m[-1].n_support_.sum()) if hasattr(m, "__getitem__") else "-"

    import tensorflow as tf
    cnn = tf.keras.models.load_model(MODEL / "mobilenetv2.keras")
    siap = lambda c: tf.keras.applications.mobilenet_v2.preprocess_input(
        tf.image.resize(tf.convert_to_tensor(c, tf.float32), (224, 224)))[None]
    jalan = lambda c: cnn(siap(c), training=False)
    jalan(citra[0])                                        # pemanasan
    t_cnn = median_ms(jalan, citra, ulang=3)
    ukuran_cnn = (MODEL / "mobilenetv2.keras").stat().st_size / 2**20

    tabel = pd.DataFrame({
        "waktu/citra (ms)": [t_fitur + t_pred, t_cnn],
        "rincian": [f"fitur {t_fitur:.1f} + prediksi {t_pred:.2f}", "resize + forward pass"],
        "ukuran model (MB)": [ukuran_svm, ukuran_cnn],
        "parameter": [f"{n_sv} support vector", f"{cnn.count_params():,}"],
    }, index=["SVM + 48 fitur", "MobileNetV2"]).round(2)
    print(tabel.to_string())
    print(f"\nCPU: {os.cpu_count()} core (logis). Median dari {len(citra)} citra.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "app/contoh")
