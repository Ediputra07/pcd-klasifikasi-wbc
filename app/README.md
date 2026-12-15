# Aplikasi demo (Streamlit)

Unggah citra **satu sel** → tampil tahap pengolahan (normalisasi latar, kanal S, Multi-Otsu,
morfologi, inti + cincin) → fitur utama → prediksi **SVM** dan **MobileNetV2** + Grad-CAM.

## Menjalankan (lokal, tanpa internet)
```bash
# dari folder repo, venv aktif
pip install -r requirements.txt
# taruh model hasil notebook di outputs/models/:
#   svm.joblib          (Drive: outputs/04)
#   mobilenetv2.keras   (Drive: outputs/05_v2)
streamlit run app/app.py
```
Model dilatih di Colab (GPU), tetapi prediksi di laptop cukup dengan CPU.
Citra di app/contoh/ berasal dari subset TestA dataset Raabin-WBC (Mousavi Kouzehkanan dkk., 2022) dan hanya dipakai untuk demonstrasi.
