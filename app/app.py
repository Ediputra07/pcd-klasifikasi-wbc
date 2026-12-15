"""Demo: Klasifikasi Sel Darah Putih (SVM berbasis fitur citra vs MobileNetV2).

Jalankan dari folder repo:  streamlit run app/app.py
Butuh model di outputs/models/: svm.joblib (notebook 04) dan mobilenetv2.keras (notebook 05).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import cv2
import joblib
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import pipeline as P, fitur as F          # noqa: E402
from src.config import CLASSES, MODEL_DIR          # noqa: E402

st.set_page_config(page_title="Klasifikasi Sel Darah Putih", layout="wide")


# ---------------- model ----------------
@st.cache_resource
def muat_svm():
    p = MODEL_DIR / "svm.joblib"
    return joblib.load(p) if p.exists() else None


@st.cache_resource
def muat_cnn():
    p = MODEL_DIR / "mobilenetv2.keras"
    if not p.exists():
        return None
    import tensorflow as tf
    model = tf.keras.models.load_model(p)
    base = next(l for l in model.layers if isinstance(l, tf.keras.Model))     # MobileNetV2 di dalam model
    grad = tf.keras.Model(base.input, [base.get_layer("out_relu").output, base.output])
    kepala = tf.keras.Sequential(model.layers[model.layers.index(base) + 1:])
    return {"tf": tf, "model": model, "grad": grad, "kepala": kepala}


def tampil_prob(prob):
    """Probabilitas per kelas sebagai tabel berbatang (skala tetap 0-1)."""
    st.dataframe(pd.DataFrame({"kelas": prob.index, "probabilitas": prob.values}),
                 column_config={"probabilitas": st.column_config.ProgressColumn(
                     "probabilitas", min_value=0.0, max_value=1.0, format="%.3f")},
                 hide_index=True, width="stretch")


def prediksi_svm(paket, fitur):
    X = pd.DataFrame([fitur])[paket["kolom"]].fillna(0)
    m = paket["model"]
    prob = m.predict_proba(X)[0]
    kelas = list(m.classes_)
    return pd.Series(prob, index=kelas).reindex(CLASSES).fillna(0)


def prediksi_cnn(c, rgb):
    tf = c["tf"]
    x = tf.image.resize(tf.convert_to_tensor(rgb, tf.float32), (224, 224))
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    with tf.GradientTape() as tape:
        fmap, _ = c["grad"](x[None])
        tape.watch(fmap)
        p = c["kepala"](fmap, training=False)
        k = int(tf.argmax(p[0]))
        skor = p[:, k]
    g = tape.gradient(skor, fmap)[0]
    cam = tf.nn.relu(tf.reduce_sum(fmap[0] * tf.reduce_mean(g, (0, 1)), -1)).numpy()
    cam = cv2.resize(cam / (cam.max() + 1e-9), (rgb.shape[1], rgb.shape[0]))
    panas = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    overlay = cv2.addWeighted(rgb, 0.55, panas, 0.45, 0)
    return pd.Series(p[0].numpy(), index=CLASSES), overlay


# ---------------- input ----------------
st.title("Klasifikasi Sel Darah Putih")
st.caption("Segmentasi inti + ekstraksi fitur citra (SVM) dibandingkan dengan MobileNetV2 · Kelompok 5 PCD")

svm, cnn = muat_svm(), muat_cnn()
with st.sidebar:
    st.header("Status model")
    st.write("SVM:", "siap" if svm else "belum ada `outputs/models/svm.joblib`")
    st.write("MobileNetV2:", "siap" if cnn else "belum ada `outputs/models/mobilenetv2.keras`")
    st.divider()
    st.caption("Masukan: citra **satu sel** hasil crop (seperti Raabin-WBC). "
               "Model dilatih pada darah normal; bukan alat diagnosis.")

contoh = sorted(p for p in (ROOT / "app" / "contoh").glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))
kiri, kanan = st.columns([2, 1])
unggah = kiri.file_uploader("Unggah citra sel", type=["jpg", "jpeg", "png", "bmp"])
pilih = kanan.selectbox("…atau pilih contoh", ["-"] + [p.name for p in contoh])

rgb = None
if unggah is not None:
    buf = np.frombuffer(unggah.read(), np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    rgb = None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
elif pilih != "-":
    rgb = P.baca_rgb(ROOT / "app" / "contoh" / pilih)

if rgb is None:
    st.info("Unggah citra atau pilih contoh untuk memulai.")
    st.stop()
if max(rgb.shape[:2]) > 1200:
    st.warning("Citra besar (bukan crop satu sel). Hasil kemungkinan tidak bermakna.")

# ---------------- tahap pengolahan ----------------
fitur, t = F.ekstrak(rgb)
ov = t["rgb_norm"].copy()
ov[t["cincin"]] = (0.6 * ov[t["cincin"]] + [100, 100, 0]).astype(np.uint8)
ov[t["mask"]] = (0.5 * ov[t["mask"]] + [0, 127, 0]).astype(np.uint8)
st.subheader("1. Tahap pengolahan citra")
tahap = [("Asli", t["rgb"]), ("Normalisasi latar", t["rgb_norm"]), ("Kanal S + median", t["s_filt"]),
         ("Mask Multi-Otsu", (t["mask_mentah"] * 255).astype(np.uint8)),
         ("Setelah morfologi", (t["mask"] * 255).astype(np.uint8)), ("Inti + cincin sitoplasma", ov)]
for col, (judul, im) in zip(st.columns(6), tahap):
    col.image(im, caption=judul, width="stretch")

st.subheader("2. Fitur utama")
tampil = {"Luas inti (px)": fitur["inti_luas"], "Jumlah lobus": fitur["inti_n_lobus"],
          "Soliditas": fitur["inti_soliditas"], "Sirkularitas": fitur["inti_sirkularitas"],
          "Rasio inti/cincin": fitur["rasio_luas_inti_cincin"], "GLCM contrast": fitur["glcm_contrast"]}
for col, (k, v) in zip(st.columns(len(tampil)), tampil.items()):
    col.metric(k, f"{v:.0f}" if k.startswith(("Luas", "Jumlah")) else f"{v:.2f}")
if fitur["inti_luas"] == 0:
    st.error("Inti tidak terdeteksi; prediksi SVM tidak dapat dipercaya.")

# ---------------- prediksi ----------------
st.subheader("3. Prediksi")
c1, c2 = st.columns(2)
with c1:
    st.markdown("**SVM (fitur citra)**")
    if svm:
        ps = prediksi_svm(svm, fitur)
        st.metric("Kelas", ps.idxmax(), f"{ps.max():.1%}")
        tampil_prob(ps)
    else:
        st.write("Model belum tersedia.")
with c2:
    st.markdown("**MobileNetV2 (CNN)**")
    if cnn:
        pc, cam = prediksi_cnn(cnn, rgb)
        st.metric("Kelas", pc.idxmax(), f"{pc.max():.1%}")
        tampil_prob(pc)
        st.image(cam, caption="Grad-CAM: area yang paling memengaruhi keputusan CNN", width=320)
    else:
        st.write("Model belum tersedia.")
st.caption("Catatan: seluruh citra basofil pada dataset berasal dari sesi akuisisi berbeda, sehingga prediksi "
           "basofil dapat dipengaruhi kondisi kamera. Akurasi turun pada citra dari sumber lain (TestB).")
