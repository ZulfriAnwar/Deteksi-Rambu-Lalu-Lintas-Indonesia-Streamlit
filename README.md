# Aplikasi Object Detection Rambu Lalu Lintas Indonesia

**Aplikasi**: Deteksi rambu lalu lintas real-time menggunakan YOLOv8n  
**Model**: `final_best_model.pt` (YOLOv8n, 6.21 MB)  
**Dataset**: Roboflow — Rambu Lalu Lintas Indonesia (21 kelas)  
**Framework**: Streamlit

---

## 📋 Daftar Isi

1. [Instalasi](#instalasi)
2. [Menjalankan Aplikasi](#menjalankan-aplikasi)
3. [Fitur](#fitur)
4. [Struktur Folder](#struktur-folder)
5. [Konfigurasi](#konfigurasi)
6. [Deployment](#deployment)
7. [Troubleshooting](#troubleshooting)

---

## 🛠️ Instalasi

### Prasyarat
- Python 3.8+ (direkomendasikan 3.9 atau 3.13)
- pip atau uv
- GPU CUDA 11.8+ (opsional, untuk inferensi lebih cepat)

### Langkah Instalasi

#### 1. Clone atau Download Folder Aplikasi
```bash
cd C:/KULIAH/Semester 7/Deep Learning/UAS/app
```

#### 2. Buat Virtual Environment (Opsional tapi Direkomendasikan)
```bash
# Menggunakan venv
python -m venv venv

# Aktivasi (Windows)
venv\Scripts\activate

# Aktivasi (Linux/Mac)
source venv/bin/activate
```

#### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

Atau menggunakan `uv` (lebih cepat):
```bash
uv pip install -r requirements.txt
```

#### 4. Verifikasi Model Tersedia
Pastikan file `../results/models/final_best_model.pt` ada:
```bash
ls ../results/models/final_best_model.pt  # Linux/Mac
dir ..\results\models\final_best_model.pt  # Windows (cmd)
```

---

## 🚀 Menjalankan Aplikasi

### Lokal (Development)
```bash
streamlit run app.py
```

Output:
```
You can now view your Streamlit app in your browser.

Local URL: http://localhost:8501
Network URL: http://<your-ip>:8501
```

Buka browser dan akses: **http://localhost:8501**

### Dengan Konfigurasi Custom

#### Gunakan CPU saja (jika GPU tidak tersedia)
Edit `config.py`:
```python
INFERENCE_CONFIG = {
    "device": "cpu"  # CPU mode (default sudah diset ke "cpu")
}
```
⚠️ **Catatan**: Jika CUDA tidak tersedia, aplikasi otomatis gunakan `device: "cpu"`. Ini lebih lambat (~50-100ms per gambar) tapi tetap bekerja.

#### Ubah Confidence Threshold Default
Edit `config.py`:
```python
INFERENCE_CONFIG = {
    "conf_threshold": 0.5  # Lebih ketat
}
```

---

## ✨ Fitur

### 1. Upload Gambar
- Support format: JPG, JPEG, PNG, BMP, WebP
- Validasi otomatis ukuran minimum (32×32)
- Preview gambar original sebelum deteksi

### 2. Real-time Object Detection
- Inferensi menggunakan YOLOv8n (6.21 MB)
- Deteksi 21 kelas rambu lalu lintas
- Confidence threshold dapat disesuaikan (0–1.0)

### 3. Visualisasi Hasil
- Bounding box dengan label dan confidence score
- Metrik: jumlah objek, waktu inferensi, FPS
- Tabel detail deteksi per kelas
- Chart distribusi objek

### 4. Panduan Interaktif
- Tab info dengan 21 kelas rambu
- Petunjuk penggunaan
- Informasi model dan performa

---

## 📁 Struktur Folder

```
app/
├── app.py                    # Aplikasi utama Streamlit
├── config.py                 # Konfigurasi (path, kelas, model)
├── requirements.txt          # Dependensi Python
├── README.md                 # File ini
├── DEPLOYMENT.md             # Panduan deployment
├── .gitignore                # Git ignore rules
├── models/
│   └── final_best_model.pt   # Model YOLOv8n (6.3 MB)
└── .streamlit/
    └── config.toml           # (Opsional) Konfigurasi Streamlit
```

---

## ⚙️ Konfigurasi

### File: `config.py`

```python
# Path model
MODEL_PATH = MODEL_DIR / "final_best_model.pt"

# Nama 21 kelas
CLASS_NAMES = {
    0: "Dilarang Berhenti",
    1: "Dilarang Masuk",
    2: "Rambu Lampu Lalu Lintas",
    3: "Banyak Pejalan Kaki",
    4: "Perlintasan Kereta Api",
    5: "Simpang Tiga Sisi Kiri",
    6: "Peringatan Penegasan",
    7: "Masuk Jalur Kiri",
    8: "Pilih Salah Satu Jalur",
    9: "Area Parkir",
    10: "Pemberhentian Bus",
    11: "Lokasi Putar Balik",
    12: "Dilarang Parkir",
    13: "Penyeberangan Pejalan Kaki",
    14: "Lampu Hijau",
    15: "Lampu Kuning",
    16: "Lampu Merah",
    17: "Dilarang Belok Kanan",
    18: "Dilarang Belok Kiri",
    19: "Wajib Berhenti",
    20: "Dilarang Putar Balik"
}

# Inferensi
INFERENCE_CONFIG = {
    "img_size": 640,           # Ukuran input
    "conf_threshold": 0.25,    # Confidence minimal
    "iou_threshold": 0.45,     # NMS IoU threshold
    "device": 0                # GPU device atau "cpu"
}

# UI
UI_CONFIG = {
    "page_title": "Deteksi Rambu Lalu Lintas Indonesia",
    "page_icon": "🚦",
    "layout": "wide",
    "initial_sidebar_state": "expanded"
}
```

### Mengubah Confidence Threshold Saat Runtime
Gunakan slider di sidebar aplikasi (tidak perlu edit config).

---

## 🌐 Deployment

### 1. Deploy ke Streamlit Cloud (Gratis)

#### Persiapan
1. Push folder `app/` ke GitHub (public atau private)
2. Pastikan `requirements.txt` ada dan lengkap

#### Langkah
1. Buka [streamlit.io/cloud](https://streamlit.io/cloud)
2. Login dengan GitHub
3. Klik "New app" → Pilih repo
4. Set `Main file path` ke: `app/app.py`
5. Deploy

#### Catatan Penting
- File model (`final_best_model.pt`, 6.21 MB) **HARUS** di-upload terpisah atau di-host di cloud storage (AWS S3, Google Drive)
- Streamlit Cloud punya limit 1 GB storage
- Gunakan `@st.cache_resource` untuk load model sekali saja

### 2. Deploy ke Server Lokal / On-Premise

```bash
# Jalankan di background (Linux)
nohup streamlit run app.py > app.log 2>&1 &

# Jalankan di background (Windows - gunakan Task Scheduler atau)
streamlit run app.py --server.port 8501 --server.address 0.0.0.0
```

Akses dari device lain di network: `http://<server-ip>:8501`

### 3. Deploy ke Docker

#### Dockerfile
```dockerfile
FROM python:3.13-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

#### Build & Run
```bash
docker build -t rambu-detector .
docker run -p 8501:8501 rambu-detector
```

### 4. Deploy ke Hugging Face Spaces

1. Buat repo baru di [huggingface.co/spaces](https://huggingface.co/spaces)
2. Pilih Streamlit sebagai SDK
3. Upload folder `app/` dan model ke repo
4. Spaces otomatis deploy aplikasi

---

## 🐛 Troubleshooting

### Error: "ModuleNotFoundError: No module named 'ultralytics'"
**Solusi**:
```bash
pip install ultralytics==8.4.238
```

### Error: "Model tidak ditemukan di: .../final_best_model.pt"
**Solusi**:
1. Pastikan file ada: `app/models/final_best_model.pt` (lokal dalam folder app)
2. Verifikasi path di `config.py`: `MODEL_PATH = MODEL_DIR / "final_best_model.pt"`
3. Jangan pindahkan model ke lokasi lain

### Error: "CUDA out of memory"
**Solusi**:
- Kurangi `img_size` di `config.py` (default 640, coba 512)
- Gunakan CPU: set `device: "cpu"` di `config.py`
- Restart aplikasi dan clear cache: `streamlit cache clear`

### Aplikasi Lambat / Inferensi Lama
**Solusi**:
1. Gunakan GPU jika tersedia: `device: 0`
2. Kurangi image size: `img_size: 480`
3. Tingkatkan confidence threshold: `conf_threshold: 0.5`

### Gambar Tidak Terdeteksi
**Solusi**:
1. Pastikan gambar mengandung rambu lalu lintas (21 kelas terdaftar)
2. Kurangi confidence threshold di sidebar (coba 0.1–0.2)
3. Periksa kualitas gambar (blur, gelap, kecil)

### Error: "device cuda:0 not found, using CPU"
**Sebab**: GPU tidak tersedia atau driver CUDA tidak terinstall  
**Solusi**: Aplikasi akan otomatis gunakan CPU (lebih lambat tapi tetap jalan)

---

## 📊 Performa Model

| Metrik | Nilai |
|--------|-------|
| **Precision (Val)** | 94.85% |
| **Recall (Val)** | 92.86% |
| **mAP@50 (Val)** | 97.98% |
| **mAP@50-95 (Val)** | 83.81% |
| **Model Size** | 6.21 MB |
| **Inference Time** | ~16 ms (GPU Tesla T4) |
| **Throughput** | ~62 img/s |
| **Jumlah Kelas** | 21 rambu lalu lintas |

---

## 📚 21 Kelas Rambu Lalu Lintas

| ID | Nama Kelas | ID | Nama Kelas |
|----|-----------|----|----|
| 0 | Dilarang Berhenti | 11 | Lokasi Putar Balik |
| 1 | Dilarang Masuk | 12 | Dilarang Parkir |
| 2 | Rambu Lampu Lalu Lintas | 13 | Penyeberangan Pejalan Kaki |
| 3 | Banyak Pejalan Kaki | 14 | Lampu Hijau |
| 4 | Perlintasan Kereta Api | 15 | Lampu Kuning |
| 5 | Simpang Tiga Sisi Kiri | 16 | Lampu Merah |
| 6 | Peringatan Penegasan | 17 | Dilarang Belok Kanan |
| 7 | Masuk Jalur Kiri | 18 | Dilarang Belok Kiri |
| 8 | Pilih Salah Satu Jalur | 19 | Wajib Berhenti |
| 9 | Area Parkir | 20 | Dilarang Putar Balik |
| 10 | Pemberhentian Bus | — | — |

---

## 📝 Lisensi & Atribusi

- **Model**: YOLOv8n (Ultralytics) — AGPL-3.0
- **Dataset**: Roboflow — Rambu Lalu Lintas Indonesia — CC BY 4.0
- **Aplikasi**: Streamlit — Apache 2.0

Atribusi dataset:
```
Roboflow — Rambu Lalu Lintas Indonesia
Workspace: kuliah-rwptj
Project: rambu-lalu-lintas-indonesia
Version: 1
License: CC BY 4.0
```

---

## 🤝 Support & Feedback

Jika mengalami masalah atau ada saran:
1. Periksa [Troubleshooting](#troubleshooting) di atas
2. Lihat log aplikasi: `streamlit run app.py` (output di terminal)
3. Baca dokumentasi Streamlit: [docs.streamlit.io](https://docs.streamlit.io)
4. Baca dokumentasi YOLOv8: [docs.ultralytics.com](https://docs.ultralytics.com)

---

## 📅 Versi & Update

**v1.0** — 15 Desember 2026
- ✅ Aplikasi Streamlit lengkap
- ✅ Model YOLOv8n terintegrasi (6.3 MB, lokal)
- ✅ 21 kelas rambu terdeteksi
- ✅ Fitur upload, visualisasi, statistik
- ✅ CPU-compatible (CUDA fallback)
- ✅ Panduan dan dokumentasi lengkap
- ✅ Siap deploy

---

**Dibuat untuk**: Universitas Trunojoyo Madura  
**Mata Kuliah**: Deep Learning (UAS)  
**Dosen**: Tim Penelitian Rambu Lalu Lintas Indonesia
