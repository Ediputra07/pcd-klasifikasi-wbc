| Notebook | Isi | PIC |
|---|---|---|
| `00_cek_data.ipynb` | Ekstrak arsip, struktur folder, jumlah per kelas, contoh citra | Edi |
| `01_praproses.ipynb` | Ruang warna (Bab 2), peningkatan kualitas (Bab 3), filter (Bab 4) | |
| `02_segmentasi.ipynb` | Otsu / K-Means / Canny + morfologi; IoU & Dice vs GrTh | |
| `03_fitur.ipynb` | Fitur bentuk, GLCM/LBP, warna → `outputs/fitur.csv` | |
| `04_klasifikasi_klasik.ipynb` | kNN / SVM / RF, grid search + k-fold, evaluasi TestA & TestB | |
| `05_cnn_mobilenetv2.ipynb` | Transfer learning, split yang sama | |
| `06_deteksi_demo.ipynb` | Lokalisasi leukosit di citra apus + IoU vs bbox JSON | |

Aturan: semua notebook membaca `data/split.csv`; angka final hanya dari TestA/TestB
dan dari satu run yang dibekukan.
