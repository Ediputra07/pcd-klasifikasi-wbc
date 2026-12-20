# Klasifikasi Sel Darah Putih: Segmentasi Inti + SVM vs MobileNetV2

[![Demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://pcd-wbc-kelompok5.streamlit.app)
![Python](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-SVM-F7931E?logo=scikitlearn&logoColor=white)
![Status](https://img.shields.io/badge/status-selesai-2ea44f)

Final Project **Pengolahan Citra Digital (kelas A)** · Kelompok 5 · Universitas Trunodjoyo Madura · 2026

Repo ini membandingkan dua pendekatan untuk mengenali lima jenis leukosit (Basophil, Eosinophil, Lymphocyte, Monocyte, Neutrophil) pada dataset Raabin-WBC: pipeline klasik berbasis segmentasi inti dan 48 fitur buatan tangan dengan SVM, dan transfer learning MobileNetV2. Keduanya dilatih dan diuji pada pembagian data yang sama.

**[Demo online](https://pcd-wbc-kelompok5.streamlit.app)** · **[Laporan (PDF)](docs/Laporan_Akhir_PCD_Kelompok_5.pdf)** · **[Notebook](notebooks/)**

## Daftar isi

- [Hasil utama](#hasil-utama)
- [Metode](#metode)
- [Hasil lengkap](#hasil-lengkap)
- [Temuan penting: jalan pintas Basophil](#temuan-penting-jalan-pintas-basophil)
- [Dataset](#dataset)
- [Mulai cepat](#mulai-cepat)
- [Struktur repo](#struktur-repo)
- [Keterbatasan](#keterbatasan)
- [Tim](#tim)
- [Referensi](#referensi)
- [Lisensi](#lisensi)

## Hasil utama

| | SVM (48 fitur) | MobileNetV2 |
|---|---|---|
| macro-F1 TestA (5 kelas, 4.339 citra) | **0,919** | 0,914 |
| Akurasi TestA | **94,8%** | 93,7% |
| macro-F1 TestB (2 kelas, sumber akuisisi lain, 2.119 citra) | 0,459 | **0,659** |
| Waktu inferensi per citra (CPU) | **55 ms** | 109 ms |
| Ukuran model | **0,52 MB** | 21,9 MB |

- Segmentasi inti: IoU **0,913**, Dice **0,953** terhadap 1.145 citra ground truth.
- Di TestA kedua model setara secara statistik. Di TestB, MobileNetV2 lebih tahan.
- Basophil bisa dikenali hanya dari warna latar citra. Lihat [temuan penting](#temuan-penting-jalan-pintas-basophil).

![Aplikasi demo](outputs/figures/demo.png)

## Metode

| Jalur | Langkah |
|---|---|
| **Klasik** | normalisasi warna latar → kanal S (HSV) + median 5×5 → Multi-Otsu 3 kelas → morfologi → 48 fitur (bentuk, warna, GLCM, LBP) → **SVM** RBF |
| **Deep learning** | resize 224×224 → **MobileNetV2** (ImageNet), latih kepala lalu fine-tuning 30 lapisan teratas → Grad-CAM |

![Tahapan segmentasi](outputs/figures/02_tahap_segmentasi.png)

Evaluasi memakai macro-F1, confusion matrix, bootstrap 1.000 kali, uji McNemar, ablasi fitur, uji jalan pintas, dan waktu inferensi. Rincian ada di Bab III laporan.

## Hasil lengkap

### Segmentasi

![IoU per metode segmentasi](outputs/figures/readme_segmentasi.png)

Kanal S memisahkan inti lebih baik daripada a* (IoU 0,907 vs 0,809 pada 20 sampel). CLAHE menurunkan IoU Multi-Otsu ke 0,759, jadi tidak dipakai. Kegagalan terbesar ada di Eosinophil (granula ikut tersegmentasi) dan Neutrophil yang lobusnya terpisah jauh.

### Kontribusi fitur

![Ablasi kelompok fitur](outputs/figures/readme_ablasi.png)

Fitur bentuk saja memberi macro-F1 0,776. Setiap kelompok fitur tambahan menaikkan skor.

### SVM vs MobileNetV2

![SVM vs MobileNetV2](outputs/figures/readme_svm_vs_cnn.png)

Selang kepercayaan 95% selisih macro-F1 di TestA memuat nol ([−0,007; 0,017]). McNemar memberi p = 0,0037: kedua model salah pada citra yang berbeda walaupun skornya mirip.

<details>
<summary>F1 per kelas, confusion matrix, dan pemilihan model</summary>

![F1 per kelas](outputs/figures/readme_f1_per_kelas.png)

| SVM | MobileNetV2 |
|---|---|
| ![CM SVM TestA](outputs/figures/04_cm_testA.png) | ![CM CNN TestA](outputs/figures/05_cm_testA.png) |
| ![CM SVM TestB](outputs/figures/04_cm_testB.png) | ![CM CNN TestB](outputs/figures/05_cm_testB.png) |

- SVM: grid search 5-fold memilih C = 10, γ = scale (CV macro-F1 0,958; kNN 0,921; Random Forest 0,933).
- MobileNetV2: versi 2 (fine-tuning hingga 20 epoch) dipilih dari val_loss terendah (0,1198 vs 0,1725), sebelum skor uji dilihat.

</details>

### Efisiensi

![Waktu inferensi](outputs/figures/readme_efisiensi.png)

Diukur pada CPU 2 core, satu citra per prediksi, median 56 citra. 97% waktu SVM habis di ekstraksi fitur; prediksinya sendiri 1,5 ms. Waktu latih: ekstraksi fitur 36 menit + grid search 5 menit (Colab CPU); MobileNetV2 sekitar 85 detik per epoch (Colab T4).

## Temuan penting: jalan pintas Basophil

Semua citra Basophil di Raabin-WBC berasal dari sesi akuisisi yang berbeda dari empat kelas lain, sehingga model bisa mengenali Basophil dari kondisi kamera, bukan dari morfologi selnya.

- Regresi logistik yang hanya melihat warna strip tepi 40 px (tanpa leukosit) mengenali Basophil dengan recall 96,6%.
- Di TestB, SVM memprediksi 839 dari 1.971 Neutrophil dan 90 dari 148 Lymphocyte sebagai Basophil. MobileNetV2 hanya 92.

F1 Basophil yang tinggi di TestA karena itu belum membuktikan model memahami morfologi Basophil.

![Grad-CAM](outputs/figures/05_gradcam.png)

## Dataset

[Raabin-WBC](https://raabindata.com/) (Kouzehkanan dkk., 2022), subset double-labeled. Citra tidak disimpan di repo; cara mengunduh dan menyiapkannya ada di [`data/README.md`](data/README.md).

| Split | Basophil | Eosinophil | Lymphocyte | Monocyte | Neutrophil | Total |
|---|---|---|---|---|---|---|
| Latih | 180 | 632 | 2.063 | 477 | 5.296 | 8.648 |
| Validasi | 32 | 112 | 364 | 84 | 935 | 1.527 |
| TestA | 89 | 322 | 1.034 | 234 | 2.660 | 4.339 |
| TestB | – | – | 148 | – | 1.971 | 2.119 |

Validasi = 15% Train, stratified, seed 42 (`data/split.csv`, dibuat oleh `python -m src.make_split`).

## Mulai cepat

**Demo di laptop.** Model final sudah ada di `outputs/models/`.

```bash
git clone https://github.com/Ediputra07/pcd-klasifikasi-wbc.git
cd pcd-klasifikasi-wbc
pip install -r requirements.txt
streamlit run app/app.py
```

Citra contoh ada di `app/contoh/` (2 per kelas, dari TestA). Ukur waktu inferensi di perangkat sendiri dengan `python -m src.ukur_waktu app/contoh`.

**Reproduksi eksperimen (Google Colab).** Jalankan berurutan; setiap notebook meng-clone repo, me-mount Google Drive, dan mengekstrak arsip dataset.

| Notebook | Isi | Runtime |
|---|---|---|
| [`00_cek_data`](notebooks/00_cek_data.ipynb) | Struktur data, jumlah per kelas, contoh citra | CPU |
| [`01_praproses`](notebooks/01_praproses.ipynb) | Normalisasi latar, kanal warna, CLAHE, filter, uji jalan pintas | CPU |
| [`02_segmentasi`](notebooks/02_segmentasi.ipynb) | Otsu, Multi-Otsu, K-Means, Canny + morfologi; IoU & Dice | CPU |
| [`03_fitur`](notebooks/03_fitur.ipynb) | Ekstraksi 48 fitur | CPU (±36 menit) |
| [`04_klasifikasi_klasik`](notebooks/04_klasifikasi_klasik.ipynb) | SVM, kNN, Random Forest, ablasi, analisis kegagalan | CPU |
| [`05_cnn_mobilenetv2`](notebooks/05_cnn_mobilenetv2.ipynb) | Transfer learning MobileNetV2, Grad-CAM | GPU T4 |

## Struktur repo

```
├── app/            aplikasi demo Streamlit + citra contoh
├── data/           split.csv + petunjuk dataset (citra tidak di-commit)
├── docs/           laporan akhir (PDF & DOCX) dan slide presentasi (PDF)
├── notebooks/      00–05, eksperimen lengkap beserta keluarannya
├── outputs/
│   ├── figures/    gambar untuk laporan & README
│   └── models/     model final: svm.joblib, mobilenetv2.keras
└── src/            pipeline, ekstraksi fitur, split data, benchmark, grafik
```

## Keterbatasan

- TestB hanya memuat dua kelas yang sangat tidak seimbang, sehingga hasilnya indikasi generalisasi, bukan ukuran akhir.
- Kinerja Basophil dipengaruhi jalan pintas kondisi akuisisi.
- Waktu inferensi diukur pada satu jenis CPU; angka mutlak berbeda di perangkat lain.
- Data berasal dari darah normal. Sistem ini bukan alat diagnosis.

## Tim

| Nama | NIM | Kontribusi |
|---|---|---|
| Edi Putra | 240441100011 | Pra-pemrosesan, segmentasi, ekstraksi fitur, SVM, MobileNetV2 versi 2 dan evaluasi, aplikasi demo dan deploy, repositori |
| Muhammad Nailul Jihar | 240441100032 | Laporan, tinjauan pustaka, verifikasi referensi |
| Muhammad Alan Al Farabi | 240441100049 | MobileNetV2 versi awal, Grad-CAM, uji aplikasi demo |

## Referensi

- Kouzehkanan, Z. M., dkk. (2022). A large dataset of white blood cells containing cell locations and types, along with segmented nuclei and cytoplasm. *Scientific Reports*, 12, 1123. https://doi.org/10.1038/s41598-021-04426-x
- Sandler, M., dkk. (2018). MobileNetV2: Inverted residuals and linear bottlenecks. *CVPR*, 4510–4520. https://doi.org/10.1109/CVPR.2018.00474
- Geirhos, R., dkk. (2020). Shortcut learning in deep neural networks. *Nature Machine Intelligence*, 2, 665–673. https://doi.org/10.1038/s42256-020-00257-z

Daftar pustaka lengkap ada di laporan.

## Lisensi

Kode dirilis di bawah [MIT License](LICENSE). Dataset Raabin-WBC tidak termasuk dan mengikuti ketentuan penyedianya.
