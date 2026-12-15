# Klasifikasi Sel Darah Putih Berbasis Segmentasi Inti dan Ekstraksi Fitur Citra Menggunakan SVM dan MobileNetV2

Final Project Pengolahan Citra Digital (kelas A), **Kelompok 5**, Universitas Trunodjoyo Madura.

| Nama | NIM | Peran |
|---|---|---|
| Muhammad Alan Al Farabi | 240441100049 | CNN MobileNetV2, aplikasi demo |
| Muhammad Nailul Jihar | 240441100032 | Laporan, tinjauan pustaka |
| Edi Putra | 240441100011 | Pra-pemrosesan, segmentasi, fitur, SVM |

Repo ini membandingkan dua cara mengenali lima jenis leukosit (Basophil, Eosinophil, Lymphocyte, Monocyte, Neutrophil) pada data Raabin-WBC. Keduanya memakai pembagian data yang sama (`data/split.csv`).

| Jalur | Langkah |
|---|---|
| **Klasik** | normalisasi warna latar → kanal S (HSV) + median 5×5 → Multi-Otsu 3 kelas → morfologi → 48 fitur (bentuk, warna, GLCM, LBP) → **SVM** RBF |
| **Deep learning** | resize 224×224 → **MobileNetV2** ImageNet, latih kepala lalu fine-tuning 30 lapisan teratas → Grad-CAM |

![Aplikasi demo](outputs/figures/demo.png)

## Hasil dalam angka

| | SVM (48 fitur) | MobileNetV2 |
|---|---|---|
| macro-F1 TestA (5 kelas, 4.339 citra) | **0,919** | 0,914 |
| akurasi TestA | 94,8% | 93,7% |
| macro-F1 TestB (2 kelas, sumber lain, 2.119 citra) | 0,459 | **0,659** |
| waktu per citra, CPU | **55 ms** | 109 ms |
| ukuran model | **0,52 MB** | 21,9 MB |

Segmentasi inti mencapai IoU **0,913** dan Dice **0,953** pada 1.145 citra ground truth.

### 1. Segmentasi

![IoU per metode segmentasi](outputs/figures/readme_segmentasi.png)

Kanal S memisahkan inti dari latar lebih baik daripada a* (IoU 0,907 vs 0,809 pada 20 sampel). CLAHE menurunkan IoU Multi-Otsu ke 0,759, dugaan kami karena kontras sitoplasma dan eritrosit ikut naik. Kami membuangnya dari pipeline. Kegagalan terbesar ada di Eosinophil (granula ikut tersegmentasi) dan Neutrophil yang lobusnya terpisah jauh.

![Tahapan segmentasi](outputs/figures/02_tahap_segmentasi.png)

### 2. Fitur

![Ablasi kelompok fitur](outputs/figures/readme_ablasi.png)

Bentuk saja sudah memberi macro-F1 0,776. LBP membedakan Basophil hampir sempurna, dan bagian "Temuan penting" di bawah menjelaskan alasannya.

### 3. SVM vs MobileNetV2

![SVM vs MobileNetV2](outputs/figures/readme_svm_vs_cnn.png)

Di TestA kedua model setara: selang kepercayaan 95% selisih macro-F1 (bootstrap 1.000 kali) memuat nol. McNemar memberi p = 0,0037, artinya kedua model salah pada citra yang berbeda walaupun skor akhirnya mirip. Di TestB, CNN unggul 0,2 poin.

![F1 per kelas](outputs/figures/readme_f1_per_kelas.png)

Grid search memilih SVM dengan C = 10 dan γ = scale (CV macro-F1 0,958; kNN 0,921; Random Forest 0,933). MobileNetV2 final adalah versi 2 (fine-tuning hingga 20 epoch). Kami memilihnya dari val_loss (0,1198 vs 0,1725), sebelum melihat skor uji.

### 4. Efisiensi

![Waktu inferensi](outputs/figures/readme_efisiensi.png)

Angka di atas berasal dari CPU 2 core, satu citra per prediksi, median 56 citra. 97% waktu SVM habis di ekstraksi fitur, prediksinya sendiri cuma 1,5 ms. Ukur ulang di laptop kalian:

```bash
python -m src.ukur_waktu app/contoh
```

Waktu latih: ekstraksi fitur 36 menit + grid search 5 menit (Colab CPU); MobileNetV2 sekitar 85 detik per epoch (Colab T4).

## Temuan penting: jalan pintas Basophil

Semua citra Basophil di Raabin-WBC berasal dari sesi akuisisi yang berbeda dari empat kelas lain. Model bisa mengenali Basophil lewat kondisi kamera, bukan lewat bentuk selnya.

- Regresi logistik yang hanya melihat warna strip tepi 40 px (tanpa leukosit) mengenali Basophil dengan recall 96,6%.
- Di TestB, SVM menebak 839 dari 1.971 Neutrophil dan 90 dari 148 Lymphocyte sebagai Basophil.

Jadi F1 Basophil yang tinggi di TestA belum membuktikan model memahami morfologi Basophil.

## Dataset

Raabin-WBC (Kouzehkanan dkk., 2022, *Scientific Reports* 12, 1123, https://doi.org/10.1038/s41598-021-04426-x), subset double-labeled. Cara mengunduh dan menyiapkan ada di [`data/README.md`](data/README.md).

| Split | Basophil | Eosinophil | Lymphocyte | Monocyte | Neutrophil | Total |
|---|---|---|---|---|---|---|
| latih | 180 | 632 | 2.063 | 477 | 5.296 | 8.648 |
| validasi | 32 | 112 | 364 | 84 | 935 | 1.527 |
| TestA | 89 | 322 | 1.034 | 234 | 2.660 | 4.339 |
| TestB | – | – | 148 | – | 1.971 | 2.119 |

Validasi = 15% Train, stratified, seed 42.

## Cara menjalankan

**Notebook (Google Colab).** Buka notebook dari GitHub, pilih *Copy to Drive*, lalu *Run all*. Setiap notebook meng-clone repo, me-mount Drive kelompok, dan mengekstrak arsip yang dibutuhkan. Jalankan 01 → 02 → 03 → 04. Notebook 05 butuh GPU dan bisa jalan terpisah.

**Aplikasi demo (lokal).**

```bash
pip install -r requirements.txt
# unduh svm.joblib (folder outputs/04) dan mobilenetv2.keras (folder outputs/05_v2) dari Drive kelompok:
# https://drive.google.com/drive/folders/1C87SIj0h0BFdIkmDkYPFzfRa_IRa7Ubb
# lalu taruh keduanya di outputs/models/
streamlit run app/app.py
```

Citra contoh dari TestA ada di `app/contoh/` (2 per kelas). Detail aplikasi: [`app/README.md`](app/README.md).

## Struktur repo

```
src/          config, make_split, pipeline (pra-proses & segmentasi), fitur,
              ukur_waktu (benchmark CPU), grafik_readme (grafik di halaman ini)
notebooks/    00–05, jalankan berurutan di Colab
app/          aplikasi demo Streamlit + citra contoh
data/         README + split.csv (citra tidak di-commit)
outputs/      figures/ (gambar laporan & README); models/ tidak di-commit
docs/         laporan & slide
```

## Status

- [x] Notebook 00–05 beserta keluarannya (05 = versi 2, fine-tuning 20 epoch)
- [x] Aplikasi demo Streamlit
- [x] Laporan Bab 1–5 (`docs/`)
- [ ] Slide presentasi (21 Desember 2026)
