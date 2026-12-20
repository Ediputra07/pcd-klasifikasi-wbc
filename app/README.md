# Aplikasi demo (Streamlit)

Unggah citra **satu sel** → tampil tahap pengolahan (normalisasi latar, kanal S, Multi-Otsu,
morfologi, inti + cincin) → fitur utama → prediksi **SVM** dan **MobileNetV2** + Grad-CAM.

Versi online: https://pcd-wbc-kelompok5.streamlit.app

## Menjalankan di laptop
```bash
# dari folder repo, venv aktif
pip install -r requirements.txt
streamlit run app/app.py   # model sudah ada di outputs/models/
```
Model dilatih di Colab (GPU), tetapi prediksi di laptop cukup dengan CPU.
Citra di app/contoh/ berasal dari subset TestA dataset Raabin-WBC (Mousavi Kouzehkanan dkk., 2022) dan hanya dipakai untuk demonstrasi.
