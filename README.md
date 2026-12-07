# Klasifikasi Sel Darah Putih Berbasis Segmentasi Inti dan Ekstraksi Fitur Citra Menggunakan SVM dan MobileNetV2

Final Project Pengolahan Citra Digital (kelas A) — **Kelompok 5**

| Nama | NIM |
|---|---|
| Muhammad Alan Al Farabi | 24-049 |
| Muhammad Nailul Jihar | 24-032 |
| Edi Putra | 24-011 |

## Ringkasan
Mengklasifikasikan lima jenis leukosit (basofil, eosinofil, limfosit, monosit,
neutrofil) pada citra mikroskopis dengan dua pendekatan:
1. **Klasik** — pra-pemrosesan → segmentasi inti → ekstraksi fitur bentuk,
   tekstur, dan warna → SVM (dibandingkan dengan kNN dan Random Forest).
2. **Deep learning** — transfer learning MobileNetV2.

## Dataset
Raabin-WBC (Mousavi Kouzehkanan dkk., 2022, *Scientific Reports* 12,
https://doi.org/10.1038/s41598-021-04426-x). Ground truth segmentasi:
Tavakoli dkk. (2021), *Scientific Reports* (s41598-021-98599-0).
Detail berkas dan cara menyiapkan: [`data/README.md`](data/README.md).

| Split | Basophil | Eosinophil | Lymphocyte | Monocyte | Neutrophil | Total |
|---|---|---|---|---|---|---|
| Train | 212 | 744 | 2.427 | 561 | 6.231 | 10.175 |
| TestA | 89 | 322 | 1.034 | 234 | 2.660 | 4.339 |
| TestB | – | – | 148 | – | 1.971 | 2.119 |

## Struktur repo
```
src/          kode bersama (config, split data, modul pipeline)
notebooks/    eksperimen per tahap (lihat notebooks/README.md)
app/          aplikasi demo Streamlit
data/         dataset (tidak di-commit)
outputs/      gambar & model hasil (model tidak di-commit)
docs/         laporan & slide
```

## Cara menjalankan
```bash
pip install -r requirements.txt
# ekstrak arsip dataset ke data/ (lihat data/README.md), lalu:
python -m src.make_split
```
Di Google Colab: clone repo, mount Drive kelompok, ekstrak arsip ke `data/`,
lalu jalankan notebook berurutan dari `00_` sampai `06_`.

## Status
- [x] Dataset diunduh & dicek
- [ ] Pra-pemrosesan
- [ ] Segmentasi + evaluasi IoU/Dice
- [ ] Ekstraksi fitur
- [ ] Klasifikasi klasik
- [ ] CNN MobileNetV2
- [ ] Demo aplikasi
- [ ] Laporan & slide
