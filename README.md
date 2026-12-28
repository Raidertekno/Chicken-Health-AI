# 🐔 Chicken Health AI

**Chicken Health AI** adalah aplikasi berbasis Deep Learning yang dikembangkan untuk melakukan klasifikasi kondisi kesehatan ayam berdasarkan citra gambar. Aplikasi ini menggunakan dua arsitektur Convolutional Neural Network (CNN), yaitu **MobileNetV2** dan **EfficientNetB0**, untuk melakukan prediksi dan membandingkan performa model.

Aplikasi dibangun menggunakan Streamlit sehingga pengguna dapat mengunggah gambar dan melihat hasil prediksi secara interaktif.

## 🌐 Live Demo

**[Chicken Health AI - Buka Aplikasi](https://chicken-health-ai-vsoyxrmyakr9dys9trinsg.streamlit.app/)**

## 🎯 Tujuan Proyek

1. Mengembangkan sistem klasifikasi kondisi kesehatan ayam berbasis citra.
2. Mengimplementasikan dua model Deep Learning, yaitu MobileNetV2 dan EfficientNetB0.
3. Membandingkan performa kedua model menggunakan metrik evaluasi.
4. Mengembangkan aplikasi berbasis web untuk menampilkan hasil prediksi secara interaktif.

## 🧠 Model Deep Learning

Proyek ini menggunakan dua model:

| Model | Deskripsi |
|---|---|
| MobileNetV2 | Arsitektur CNN yang dirancang agar efisien dan ringan. |
| EfficientNetB0 | Arsitektur CNN yang menyeimbangkan efisiensi komputasi dan performa klasifikasi. |

Kedua model menggunakan pendekatan Transfer Learning dengan bobot awal ImageNet dan ukuran input gambar 224 × 224 piksel.

## 📊 Evaluasi Model

Evaluasi dilakukan untuk mengetahui dan membandingkan performa MobileNetV2 dan EfficientNetB0.

Metrik evaluasi yang digunakan meliputi:

- Accuracy
- Precision
- Recall
- F1-Score

Hasil perbandingan model disimpan dalam file `model_comparison.csv` dan dapat dilihat melalui halaman **Perbandingan Model** pada aplikasi.

> Catatan: Tambahkan angka hasil evaluasi aktual dari `model_comparison.csv` sebelum pengumpulan.

## 📁 Dataset

Dataset yang digunakan merupakan dataset citra ayam untuk kebutuhan klasifikasi kondisi kesehatan ayam.

- **Sumber dataset:** [Isi nama dan URL sumber dataset]
- **Jumlah gambar:** [Isi jumlah gambar]
- **Jumlah kelas:** [Isi jumlah kelas]
- **Nama kelas:** [Isi nama setiap kelas]

Dataset digunakan untuk proses pelatihan, validasi, dan pengujian model.

## ✨ Fitur Aplikasi

### 1. Overview
Menampilkan informasi umum mengenai proyek Chicken Health AI.

### 2. Prediksi Gambar
Pengguna dapat mengunggah gambar ayam untuk mendapatkan hasil klasifikasi menggunakan model Deep Learning.

### 3. Perbandingan Model
Menampilkan perbandingan performa MobileNetV2 dan EfficientNetB0 berdasarkan hasil evaluasi.

## 🛠️ Teknologi yang Digunakan

- Python
- TensorFlow
- Keras
- Streamlit
- NumPy
- Pandas
- Pillow
- Plotly

## 📂 Struktur Repository

```text
Chicken-Health-AI/
│
├── app.py
├── requirements.txt
├── class_names.json
├── model_comparison.csv
│
├── models/
│   ├── mobilenetv2.keras
│   └── efficientnetb0.keras
│
└── README.md
```

## ⚙️ Instalasi dan Menjalankan Aplikasi

### 1. Clone Repository

```bash
git clone https://github.com/Raidertekno/Chicken-Health-AI.git
```

### 2. Masuk ke Folder Proyek

```bash
cd Chicken-Health-AI
```

### 3. Instalasi Dependencies

```bash
pip install -r requirements.txt
```

### 4. Jalankan Aplikasi

```bash
streamlit run app.py
```

Aplikasi akan berjalan secara lokal melalui browser pada alamat:

```text
http://localhost:8501
```

## 🚀 Deployment

Aplikasi ini di-deploy menggunakan **Streamlit Community Cloud** dan terhubung langsung dengan repository GitHub.

Link aplikasi:

https://chicken-health-ai-vsoyxrmyakr9dys9trinsg.streamlit.app/

## 👨‍💻 Pengembang

Proyek ini dikembangkan sebagai bagian dari **Ujian Akhir Praktikum (UAP) Machine Learning**.

**Program Studi:** Informatika  
**Universitas:** Universitas Muhammadiyah Malang

---

**Chicken Health AI — Deep Learning Based Chicken Image Classification.**
