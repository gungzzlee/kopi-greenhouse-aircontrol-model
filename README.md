# Kopi Greenhouse AirControl — Model CNN Klasifikasi Penyakit Daun Kopi

Workspace training ulang dan evaluasi model **Convolutional Neural Network (CNN)** untuk klasifikasi penyakit daun kopi pada ekosistem **IQACS (`kopi-greenhouse-aircontrol`)**. Pipeline ini dirancang untuk mendeteksi 4 kondisi daun kopi (`miner`, `nodisease`, `phoma`, `rust`) menggunakan arsitektur **MobileNetV2** (transfer learning + fine-tuning) maupun **Custom CNN**, dan telah disesuaikan agar berjalan optimal menggunakan **GPU NVIDIA (RTX 4050) di WSL2 Ubuntu**.

---

## Preview / Screenshot Aplikasi

Berikut adalah preview hasil training, kurva akurasi/loss, dan confusion matrix dari model terbaru (`4Class_mobilenetv2_20261203_133918`):

| Sampel Dataset Daun Kopi | Grafik Training & Validasi | Confusion Matrix Evaluasi |
| :---: | :---: | :---: |
| ![Sampel Dataset](models/4Class_mobilenetv2_20261203_133918/display_images.jpg) | ![Training Validation Plots](models/4Class_mobilenetv2_20261203_133918/training_validation_plots.png) | ![Confusion Matrix](models/4Class_mobilenetv2_20261203_133918/confusion_matrix.png) |

---

## Video Demo

Tonton video demo penggunaan dan hasil klasifikasi model di YouTube:

[![Tonton Video Demo di YouTube](https://img.shields.io/badge/YouTube-Tonton%20Video%20Demo-red?style=for-the-badge&logo=youtube)](https://www.youtube.com/watch?v=YOUR_VIDEO_ID)

> **Catatan:** Ganti `YOUR_VIDEO_ID` dengan link video demo YouTube Anda yang sebenarnya.

---

## Fitur Utama

- **Klasifikasi 4 Kelas Penyakit Daun Kopi**: Mendeteksi `miner`, `nodisease` (daun sehat), `phoma`, dan `rust` dengan input gambar `256 × 256 × 3` serta layer `Rescaling` (`0–255`) yang tertanam langsung di dalam model.
- **Pembersihan Data Otomatis (Anti Data Leakage)**: Deteksi gambar identik (MD5) dan hampir identik (dHash, jarak ≤ 8) sebelum stratified split `80/10/10` per kelas × sumber data.
- **Penanganan Ketimpangan Kelas**: Menggunakan `class_weight='balanced'` untuk menyeimbangkan kelas minoritas (`phoma` & `miner`) terhadap kelas mayoritas (`rust` & `nodisease`).
- **2-Stage Transfer Learning & Fine-Tuning**: Mendukung `MODEL_ARCH = 'mobilenetv2'` (default, dengan learning rate fine-tuning `3e-5` yang stabil) serta opsi `'custom_cnn'`.
- **Dukungan GPU NVIDIA di WSL2**: Deteksi otomatis path WSL (`/mnt/d/...`) atau Windows (`D:/...`) dan aktivasi `set_memory_growth(gpu, True)` agar aman di VRAM 6 GB.
- **Ekspor Lengkap & Siap Integrasi Backend**: Menghasilkan model `.keras` dan `.h5`, `class_indices.json`, `class_names.json`, `classification_report.txt`, `test_split.csv`, serta grafik evaluasi. Urutan label `['miner', 'nodisease', 'phoma', 'rust']` sudah sinkron dengan backend `kopi-greenhouse-aircontrol-web`.
- **Skrip Pengujian Kustom**: Tersedia `test_custom.py` dan `test_custom.ipynb` untuk menguji model secara langsung di luar notebook training.

---

## Teknologi yang Dipakai

- **Bahasa Pemrograman**: Python `3.10.12`
- **Deep Learning & Computer Vision**: TensorFlow `2.17.0` (dengan dukungan CUDA GPU), Keras, Pillow
- **Data & Evaluasi**: NumPy `1.26.4`, Pandas, Scikit-learn `1.5.2`, Matplotlib `3.9.4`, Seaborn `0.13.2`
- **API & Serving**: FastAPI `0.115.0`, Uvicorn `0.31.0`, Python-Multipart
- **Environment & Notebook**: Jupyter Notebook, IPykernel, WSL2 Ubuntu + NVIDIA CUDA

---

## Struktur Folder

```text
kopi-greenhouse-aircontrol-model/
├── cnn-for-classification-of-coffee-leaf-diseases.ipynb
├── test_custom.py
├── test_custom.ipynb
├── data/
│   ├── Coffee Leaf Diseases/Coffee leaf Diseases/   # 4 kelas aktif (Healthy, Miner, Phoma, Rust); Red Spider Mite sementara dikecualikan
│   ├── drive-download-20240530T171920Z-001/         # 4 kelas (Healthy, Miner, Phoma, Rust); ikut digabung ke training
│   └── test_data/content/test_data/                 # TIDAK dipakai: seluruh isinya identik dengan Coffee Leaf Diseases
├── models/                                          # Output model (.keras / .h5), class_indices.json & grafik
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Cara Instalasi & Menjalankan

### 1. Clone Repository

```bash
git clone https://github.com/gungzzlee/kopi-greenhouse-aircontrol-model.git
cd kopi-greenhouse-aircontrol-model
```

### 2. Setup Environment (WSL2 Ubuntu + GPU)

Jika menggunakan environment WSL Ubuntu yang sudah terkonfigurasi (`/home/agungkurniawan/sibi-recognition/venv`), Anda bisa langsung menjalankan Jupyter:

```bash
cd /mnt/d/Projects/IQACS/kopi-greenhouse-aircontrol-model
/home/agungkurniawan/sibi-recognition/venv/bin/jupyter notebook
```

Atau buat virtual environment baru di WSL:

```bash
wsl -d Ubuntu
mkdir -p ~/kopi-model-env && cd ~/kopi-model-env
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r /mnt/d/Projects/IQACS/kopi-greenhouse-aircontrol-model/requirements.txt
pip install tensorflow[and-cuda]==2.17.0
python -m ipykernel install --user --name kopi-greenhouse-model --display-name "Python (Kopi Greenhouse GPU - WSL)"
```

### 3. Menjalankan Training di VS Code / Jupyter

1. Buka folder lewat WSL (`code /mnt/d/Projects/IQACS/kopi-greenhouse-aircontrol-model`) atau sambungkan Jupyter ke WSL kernel.
2. Buka `cnn-for-classification-of-coffee-leaf-diseases.ipynb`.
3. Pilih kernel **`Python (Kopi Greenhouse GPU - WSL)`** (`kopi-greenhouse-model`).
4. Jalankan seluruh cell. Hasil training otomatis tersimpan ke `models/4Class_<MODEL_ARCH>_YYYYMMDD_HHMMSS/`.

### 4. Menguji Model (`test_custom.py`)

```bash
python test_custom.py
```

---

## Lisensi

Project ini dilisensikan di bawah **Non-Commercial Attribution License (Portfolio & Reference Use)** — lihat file [LICENSE](LICENSE) untuk detail lengkapnya.

- **Penggunaan Non-Komersial**: Bebas digunakan untuk keperluan pribadi, edukasi, riset, dan portofolio.
- **Atribusi Wajib**: Wajib mencantumkan kredit kepada **Agung Kurniawan** dan tautan ke repository sumber: [https://github.com/gungzzlee/kopi-greenhouse-aircontrol-model](https://github.com/gungzzlee/kopi-greenhouse-aircontrol-model).
