# Data

Dataset **tidak** disimpan di repo. Sumber: Raabin-WBC (https://raabindata.com/,
indeks unduhan https://dl.raabindata.com/Index%20of%20WBC%20Data/).

| Berkas | Folder di Raabin | Isi |
|---|---|---|
| `Train.rar` | `WBC Cropped_double_labeled` | 10.175 sel, 5 kelas |
| `TestA.rar` | `WBC Cropped_double_labeled` | 4.339 sel, 5 kelas |
| `TestB.zip` | `WBC Cropped_double_labeled` | 2.119 sel, 2 kelas (Lymphocyte, Neutrophil), ukuran citra berbeda |
| `GrTh.zip` | `WBC nucleus_cytoplasm_GT` | 1.145 sel: `Original/` + `Ground Truth/` (5 kelas) |
| `95-9-1-3.zip` | `WBC First_microscope` | 28 citra apus penuh + JSON bounding box (untuk demo deteksi) |
| `source_code_first_microscope.rar` | `WBC First_microscope` | contoh skrip ekstraksi sel dari JSON |

Salinan arsip ada di folder Google Drive kelompok. Ekstrak ke `data/` sehingga strukturnya:

```
data/
  Train/Train/<Kelas>/*.jpg
  TestA/TestA/<Kelas>/*.jpg
  TestB/Test-B/<Kelas>/*.jpg
  GrTh/GrTh/GrTh/{Original,Ground Truth}/<Kelas>/*.jpg
  95-9-1-3/{images,jsons}/
```

Lalu jalankan `python -m src.make_split` untuk membuat `data/split.csv`.
