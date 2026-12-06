# Kopi Greenhouse AirControl — Model CNN Klasifikasi Penyakit Daun Kopi

Workspace training ulang model CNN klasifikasi penyakit daun kopi untuk ekosistem **IQACS (`kopi-greenhouse-aircontrol`)**, disesuaikan untuk berjalan menggunakan **GPU NVIDIA (RTX 4050) di WSL2 Ubuntu** (pola yang sama dengan `D:\Projects\SIBI Recognition Lecturers\Backend`).

## Struktur Folder

```text
kopi-greenhouse-aircontrol-model/
├── cnn-for-classification-of-coffee-leaf-diseases.ipynb
├── data/
│   ├── Coffee Leaf Diseases/Coffee leaf Diseases/   # 4 kelas aktif (Healthy, Miner, Phoma, Rust); Red Spider Mite sementara dikecualikan
│   ├── drive-download-20240530T171920Z-001/         # 4 kelas (Healthy, Miner, Phoma, Rust); ikut digabung ke training
│   └── test_data/content/test_data/                 # TIDAK dipakai: seluruh isinya identik dengan Coffee Leaf Diseases
├── models/                                          # Output model (.keras / .h5), class_indices.json & grafik
├── requirements.txt
└── README.md
```

## Menjalankan Training dengan GPU via WSL Ubuntu

TensorFlow `2.17.0` dengan dukungan CUDA GPU di mesin ini sudah siap di environment **WSL Ubuntu** (`/home/agungkurniawan/sibi-recognition/venv`, Python `3.10.12`, terdeteksi `NVIDIA GeForce RTX 4050 Laptop GPU`).

### 1. Buka Project di WSL Ubuntu (VS Code / Jupyter)
- **Dari terminal WSL:**
  ```bash
  cd /mnt/d/Projects/IQACS/kopi-greenhouse-aircontrol-model
  /home/agungkurniawan/sibi-recognition/venv/bin/jupyter notebook
  ```
- **Dari VS Code:**
  1. Buka folder lewat WSL (`code /mnt/d/Projects/IQACS/kopi-greenhouse-aircontrol-model`) atau sambungkan Jupyter ke WSL kernel.
  2. Buka `cnn-for-classification-of-coffee-leaf-diseases.ipynb`.
  3. Pilih kernel **`Python (Kopi Greenhouse GPU - WSL)`** (`kopi-greenhouse-model`).

### 2. (Opsional) Jika Ingin Membuat Venv Terpisah di WSL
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

## Catatan Penyesuaian GPU, Pipeline 4 Kelas & Output

- Notebook dikonfigurasi untuk **4 kelas** (`miner`, `nodisease`, `phoma`, `rust` — di mana `Healthy` dipetakan ke `nodisease`, sedangkan folder `Red Spider Mite` sementara dikecualikan karena jumlah datanya masih sangat sedikit):
  - Urutan label (`class_names.json` / `class_indices.json`): `['miner', 'nodisease', 'phoma', 'rust']`.
  - Input model **`256 × 256 × 3`** dengan layer `Rescaling` tertanam di dalam model (menerima piksel `0–255` langsung).
  - Training memakai **gabungan dua sumber data** (`Coffee Leaf Diseases` + `drive-download-20240530T171920Z-001`). Folder `test_data` tidak dipakai karena isinya sama persis dengan data training, sehingga hasil uji darinya tidak valid.
  - Pembersihan data otomatis sebelum split 80/10/10 (stratified per kelas × sumber): gambar identik (MD5) dan hampir identik (dHash, jarak ≤ 8) dikelompokkan dan hanya disimpan satu; kelompok yang labelnya bentrok dibuang semua. Ini mencegah *data leakage* dan *label noise*, ditambah `class_weight='balanced'` untuk menangani ketimpangan kelas (`phoma` & `miner` vs `rust`/`nodisease`).
  - Mendukung pilihan `MODEL_ARCH = 'mobilenetv2'` (default, 2-stage transfer learning + fine-tuning dengan LR fine-tuning `3e-5` agar stabil) maupun `'custom_cnn'`.
  - **Catatan Integrasi Backend**: Urutan kelas `['miner', 'nodisease', 'phoma', 'rust']` sudah cocok dengan `class_names` pada `kopi-greenhouse-aircontrol-web/public/classify/app/main.py`.
- Cell awal mendeteksi path WSL (`/mnt/d/...`) atau Windows (`D:/...`) secara otomatis serta mengaktifkan `set_memory_growth(gpu, True)` agar VRAM 6 GB RTX 4050 aman.
- Hasil training otomatis tersimpan ke `models/4Class_<MODEL_ARCH>_YYYYMMDD_HHMMSS/`:
  - `coffee_leaf_cnn_best.keras`, `coffee_leaf_cnn.keras`, `coffee_leaf_cnn.h5`
  - `class_indices.json`, `class_names.json`
  - `classification_report.txt` (termasuk akurasi per sumber data)
  - `test_split.csv` (daftar file test set, untuk uji ulang di luar notebook)
  - `display_images.jpg`, `training_validation_plots.png`, `confusion_matrix.png`
