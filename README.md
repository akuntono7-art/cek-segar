# Cek Segar

Deteksi buah dan sayur busuk dari foto (MobileNetV3, 14 jenis x segar/busuk).

## 1. Pasang library
Disarankan Python 3.10 - 3.12.

    python -m venv .venv
    .venv\Scripts\activate          # Windows
    source .venv/bin/activate       # Mac/Linux
    pip install -r requirements.txt

## 2. Unduh dataset
"Fruit and Vegetable Disease (Healthy vs Rotten)" (perlu login Kaggle):
https://www.kaggle.com/datasets/muhammad0subhan/fruit-and-vegetable-disease-healthy-vs-rotten

Ekstrak ke folder `data/`. Folder yang dipakai adalah yang langsung berisi
Apple__Healthy, Apple__Rotten, dan seterusnya.

## 3. Latih model

    python train.py --data "data/Fruit And Vegetable Diseases Dataset"

Sesuaikan path dengan nama folder hasil ekstrak. Coba cepat dulu dengan
`--epoch-awal 1 --epoch-finetune 1`. Tanpa GPU bisa sangat lama; alternatifnya
latih di Kaggle Notebook atau Google Colab, lalu salin folder `model/`.

## 4. Jalankan aplikasi

    streamlit run app.py

## Keterbatasan
- Hanya mengenali 14 jenis. Foto benda lain tetap ditebak sebagai salah satunya.
- Hanya menilai tampilan luar, bukan penentu aman atau tidaknya dimakan.
- Hanya file duplikat persis yang dibuang. Foto yang mirip atau hasil augmentasi
  bisa tersebar di data latih dan uji, sehingga skor uji bisa terlalu tinggi.
- Latar foto dataset bisa berbeda dari kondisi nyata. Uji dengan foto sendiri.
