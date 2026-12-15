# Klasifikasi Sel Darah Putih Berbasis Segmentasi Inti dan Ekstraksi Fitur Citra Menggunakan SVM dan MobileNetV2

Final Project Pengolahan Citra Digital (kelas A) — **Kelompok 5**

| Nama | NIM | Peran |
|---|---|---|
| Muhammad Alan Al Farabi | 240441100049 | CNN MobileNetV2, aplikasi demo |
| Muhammad Nailul Jihar | 240441100032 | Laporan, tinjauan pustaka |
| Edi Putra | 240441100011 | Pra-pemrosesan, segmentasi, fitur, SVM |

## Ringkasan
Mengklasifikasikan lima jenis leukosit (basofil, eosinofil, limfosit, monosit, neutrofil) dengan dua pendekatan:
1. **Klasik** — normalisasi warna latar → kanal S (HSV) + median → segmentasi inti Multi-Otsu → morfologi
   → 48 fitur (bentuk, warna inti & sitoplasma, GLCM, LBP) → **SVM** (dibandingkan dengan kNN dan Random Forest).
2. **Deep learning** — transfer learning **MobileNetV2** (dua tahap: kepala lalu fine-tuning).

Kedua pendekatan memakai pembagian data yang sama (`data/split.csv`).

## Hasil utama
**Segmentasi inti** (1.145 citra ground truth GrTh, metode Multi-Otsu): IoU **0,913**, Dice **0,953**.
CLAHE menurunkan IoU menjadi 0,759; Canny 0,643.

**Klasifikasi** (macro-F1):

| Data uji | SVM (fitur citra) | MobileNetV2 |
|---|---|---|
| TestA (5 kelas, 4.339 citra) | 0,919 (akurasi 94,8%) | 0,914 (akurasi 93,7%) |
| TestB (2 kelas, sumber berbeda, 2.119 citra) | 0,459 | **0,659** |

Di TestA selisih macro-F1 tidak bermakna (bootstrap CI95% selisih SVM−CNN: −0,007 s.d. 0,017);
di TestB CNN jauh lebih tahan (CI95%: −0,249 s.d. −0,150). Model CNN final = versi 2
(fine-tuning 20 epoch, val_loss terbaik 0,1198 vs 0,1725 pada versi 1).

**Temuan penting:** seluruh citra basofil berasal dari sesi akuisisi yang berbeda dari kelas lain.
Basofil dapat ditebak hanya dari warna latar (recall 96,6%), dan pada TestB SVM memprediksi
43% neutrofil dan 61% limfosit sebagai basofil. Performa basofil harus ditafsirkan dengan hati-hati.

## Dataset
Raabin-WBC (Mousavi Kouzehkanan dkk., 2022, *Scientific Reports* 12,
https://doi.org/10.1038/s41598-021-04426-x). Ground truth segmentasi: Tavakoli dkk. (2021), *Scientific Reports*.
Detail berkas dan cara menyiapkan: [`data/README.md`](data/README.md).

| Split | Basophil | Eosinophil | Lymphocyte | Monocyte | Neutrophil | Total |
|---|---|---|---|---|---|---|
| train | 180 | 632 | 2.063 | 477 | 5.296 | 8.648 |
| val | 32 | 112 | 364 | 84 | 935 | 1.527 |
| TestA | 89 | 322 | 1.034 | 234 | 2.660 | 4.339 |
| TestB | – | – | 148 | – | 1.971 | 2.119 |

## Struktur repo
```
src/          kode bersama: config, split data, pipeline (pra-proses & segmentasi), fitur
notebooks/    00–05, dijalankan berurutan di Google Colab (lihat notebooks/README.md)
app/          aplikasi demo Streamlit
data/         README + split.csv (citra tidak di-commit)
outputs/      figures/ (gambar untuk laporan), models/ (model tidak di-commit)
docs/         laporan & slide
```

## Cara menjalankan
**Notebook (Colab):** buka dari GitHub, *Copy to Drive*, *Run all*. Setiap notebook meng-clone repo,
me-mount Drive kelompok, dan mengekstrak arsip yang diperlukan. Urutan: 01 → 02 → 03 → 04; 05 (GPU) bebas.

**Aplikasi demo (lokal):**
```bash
pip install -r requirements.txt
# unduh svm.joblib (Drive outputs/04) dan mobilenetv2.keras (Drive outputs/05) ke outputs/models/
streamlit run app/app.py
```

## Status
- [x] Dataset diunduh & dicek, split dibuat
- [x] Pra-pemrosesan + uji jalan pintas (notebook 01)
- [x] Segmentasi + evaluasi IoU/Dice (notebook 02)
- [x] Ekstraksi fitur (notebook 03)
- [x] Klasifikasi klasik + ablasi fitur (notebook 04)
- [x] CNN MobileNetV2 + Grad-CAM (notebook 05)
- [x] Kode aplikasi demo
- [ ] Uji demo di laptop presentasi
- [ ] Laporan & slide
