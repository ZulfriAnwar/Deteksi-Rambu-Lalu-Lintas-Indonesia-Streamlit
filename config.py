# Konfigurasi aplikasi Object Detection Streamlit
# Rambu Lalu Lintas Indonesia — YOLOv8n

import os
from pathlib import Path

# Path direktori
APP_DIR = Path(__file__).parent
MODEL_DIR = APP_DIR / "models"

# Path model final (lokal dalam folder app/)
MODEL_PATH = MODEL_DIR / "final_best_model.pt"

# Nama kelas rambu (21 kelas)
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

# Konfigurasi inferensi
INFERENCE_CONFIG = {
    "img_size": 640,
    "conf_threshold": 0.25,
    "iou_threshold": 0.45,
    "device": "cpu"  # 0 untuk GPU, 'cpu' untuk CPU
}

# Konfigurasi UI
UI_CONFIG = {
    "page_title": "Deteksi Rambu Lalu Lintas Indonesia",
    "page_icon": "🚦",
    "layout": "wide",
    "initial_sidebar_state": "expanded"
}

# Validasi path model
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model tidak ditemukan di: {MODEL_PATH}")
