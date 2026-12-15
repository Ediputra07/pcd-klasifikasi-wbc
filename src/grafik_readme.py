"""Grafik ringkas untuk README (statis, PNG)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import sys
OUT = sys.argv[1] if len(sys.argv) > 1 else "outputs/figures"
BLUE, ORANGE, INK, INK2, GRID, BASE, NEUTRAL = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#c9ced6"
plt.rcParams.update({"font.family": "Inter", "font.size": 11, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": BASE, "figure.dpi": 150})

def gaya(ax, grid_axis="x"):
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(BASE)
    ax.grid(axis=grid_axis, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.tick_params(length=0)

def judul(fig, t, sub):
    fig.text(0.02, 0.97, t, fontsize=14, fontweight="bold", va="top", color=INK)
    fig.text(0.02, 0.905, sub, fontsize=10.5, va="top", color=INK2)

def hbar(ax, labels, vals, colors, fmt="{:.3f}", xmax=1.0):
    y = range(len(labels))[::-1]
    for yi, v, c in zip(y, vals, colors):
        ax.barh(yi, v, height=0.62, color=c)
        ax.text(v + xmax * 0.012, yi, fmt.format(v), va="center", fontsize=10, color=INK)
    ax.set_yticks(list(y)); ax.set_yticklabels(labels)
    ax.set_xlim(0, xmax)

# 1. segmentasi
seg = [("Multi-Otsu + normalisasi + median", .913), ("Multi-Otsu tanpa pra-pemrosesan", .901),
       ("K-Means k=4", .893), ("Otsu tanpa pra-pemrosesan", .885), ("K-Means k=3", .838),
       ("Otsu + normalisasi", .807), ("Multi-Otsu + CLAHE", .759), ("Canny", .643), ("Otsu + CLAHE", .404)]
fig, ax = plt.subplots(figsize=(8.6, 4.8)); fig.subplots_adjust(left=0.36, right=0.95, top=0.80, bottom=0.11)
hbar(ax, [s[0] for s in seg], [s[1] for s in seg], [BLUE] + [NEUTRAL] * (len(seg) - 1))
gaya(ax); ax.set_xlabel("IoU rata-rata terhadap ground truth")
judul(fig, "Segmentasi inti: Multi-Otsu pada kanal S paling akurat", "IoU pada 1.145 citra GrTh Raabin-WBC. CLAHE menurunkan akurasi.")
fig.savefig(f"{OUT}/readme_segmentasi.png"); plt.close(fig)

# 2. SVM vs CNN macro-F1
import numpy as np
grp = ["TestA\n(sesumber, 5 kelas)", "TestB\n(sumber lain, 2 kelas)"]
svm, cnn = [.919, .459], [.914, .659]
fig, ax = plt.subplots(figsize=(8.6, 4.6)); fig.subplots_adjust(left=0.08, right=0.97, top=0.78, bottom=0.17)
x = np.arange(2); w = 0.34
for off, vals, c, n in ((-w / 2 - .01, svm, BLUE, "SVM (48 fitur)"), (w / 2 + .01, cnn, ORANGE, "MobileNetV2")):
    ax.bar(x + off, vals, w, color=c, label=n)
    for xi, v in zip(x + off, vals): ax.text(xi, v + .015, f"{v:.3f}", ha="center", fontsize=10.5, color=INK)
ax.set_xticks(x); ax.set_xticklabels(grp); ax.set_ylim(0, 1.05); ax.set_ylabel("macro-F1")
gaya(ax, "y"); ax.spines["bottom"].set_visible(True)
ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=10, labelcolor=INK2)
judul(fig, "Setara di TestA, CNN lebih tahan di TestB", "TestA: selisih tidak bermakna (CI 95% [−0.007, 0.017]). TestB: CNN unggul (CI [−0.249, −0.150]).")
fig.savefig(f"{OUT}/readme_svm_vs_cnn.png"); plt.close(fig)

# 3. F1 per kelas TestA
kel = ["Basophil", "Eosinophil", "Lymphocyte", "Monocyte", "Neutrophil"]
fs, fc = [.971, .793, .972, .894, .965], [1.0, .751, .973, .892, .955]
fig, ax = plt.subplots(figsize=(8.6, 4.6)); fig.subplots_adjust(left=0.08, right=0.97, top=0.74, bottom=0.11)
x = np.arange(5); w = 0.36
for off, vals, c, n in ((-w / 2 - .01, fs, BLUE, "SVM"), (w / 2 + .01, fc, ORANGE, "MobileNetV2")):
    ax.bar(x + off, vals, w, color=c, label=n)
    for xi, v in zip(x + off, vals): ax.text(xi, v + .015, f"{v:.2f}", ha="center", fontsize=9.5, color=INK)
ax.set_xticks(x); ax.set_xticklabels(kel); ax.set_ylim(0, 1.1); ax.set_ylabel("F1 (TestA)")
gaya(ax, "y"); ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2, fontsize=10, labelcolor=INK2)
judul(fig, "Eosinophil kelas tersulit bagi kedua model", "F1 per kelas pada TestA. CNN paling sering salah menebak Neutrophil sebagai Eosinophil (192 citra).")
fig.savefig(f"{OUT}/readme_f1_per_kelas.png"); plt.close(fig)

# 4. ablasi
abl = [("Bentuk saja (10)", .776), ("+ GLCM (14)", .836), ("+ GLCM + LBP (24)", .869), ("+ GLCM + warna (38)", .904), ("Semua fitur (48)", .919)]
fig, ax = plt.subplots(figsize=(8.6, 3.9)); fig.subplots_adjust(left=0.25, right=0.95, top=0.76, bottom=0.13)
hbar(ax, [a[0] for a in abl], [a[1] for a in abl], [NEUTRAL] * 4 + [BLUE])
gaya(ax); ax.set_xlabel("macro-F1 SVM pada TestA")
judul(fig, "Setiap kelompok fitur menambah akurasi", "Ablasi: SVM dilatih ulang dengan kelompok fitur bertahap (jumlah fitur dalam kurung).")
fig.savefig(f"{OUT}/readme_ablasi.png"); plt.close(fig)

# 5. efisiensi
fig, ax = plt.subplots(figsize=(8.6, 3.6)); fig.subplots_adjust(left=0.25, right=0.93, top=0.70, bottom=0.17)
ax.barh(1, 53.5, .55, color=BLUE); ax.barh(1, 1.5, .55, left=53.5, color="#0d4f9e")
ax.barh(0, 109.1, .55, color=ORANGE)
ax.text(55.3 + 1.5, 1, "55.3 ms  (ekstraksi fitur 53.5 + prediksi 1.5)", va="center", fontsize=10)
ax.text(109.1 + 1.5, 0, "109.1 ms", va="center", fontsize=10)
ax.set_yticks([1, 0]); ax.set_yticklabels(["SVM + 48 fitur", "MobileNetV2"]); ax.set_xlim(0, 150)
gaya(ax); ax.set_xlabel("waktu inferensi per citra (ms, median, CPU 2 core)")
judul(fig, "SVM sekitar 2× lebih cepat di CPU", "Ukuran model: SVM 0.52 MB vs MobileNetV2 21.9 MB (2.26 juta parameter).")
fig.savefig(f"{OUT}/readme_efisiensi.png"); plt.close(fig)
print("ok")
