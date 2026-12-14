| Notebook | Isi | PIC |
|---|---|---|
| `00_cek_data.ipynb` | Ekstrak arsip, struktur folder, jumlah per kelas, contoh citra | Edi |
| `01_praproses.ipynb` | Normalisasi latar, ruang warna (Bab 2), CLAHE (Bab 3), filter (Bab 4), uji jalan pintas | Edi |
| `02_segmentasi.ipynb` | Otsu / Multi-Otsu / K-Means / Canny + morfologi; IoU & Dice vs GrTh | Edi |
| `03_fitur.ipynb` | 48 fitur bentuk, warna (inti + cincin), GLCM/LBP → `outputs/03/fitur.csv` | Edi |
| `04_klasifikasi_klasik.ipynb` | SVM grid search + kNN/RF, TestA & TestB, uji tanpa warna, analisis kegagalan | Edi |
| `05_cnn_mobilenetv2.ipynb` | Transfer learning MobileNetV2, split yang sama, Grad-CAM | Alan |
| `06_deteksi_demo.ipynb` | Lokalisasi leukosit di citra apus + IoU vs bbox JSON | |

Aturan: semua notebook membaca `data/split.csv`; angka final hanya dari TestA/TestB
dan dari satu run yang dibekukan.
