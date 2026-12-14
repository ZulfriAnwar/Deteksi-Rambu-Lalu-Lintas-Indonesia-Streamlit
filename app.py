#!/usr/bin/env python3
"""
Aplikasi Streamlit: Object Detection Rambu Lalu Lintas Indonesia
Model: YOLOv8n (final_best_model.pt)
Fitur: Upload gambar, deteksi real-time, visualisasi bounding box, statistik
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image
import time
from pathlib import Path
import torch

# Import config
from config import MODEL_PATH, CLASS_NAMES, INFERENCE_CONFIG, UI_CONFIG

# ============================================================================
# Konfigurasi Streamlit
# ============================================================================
st.set_page_config(**UI_CONFIG)

# CSS custom untuk styling
st.markdown("""

<style>
    /* Layout utama */
    .main {
        padding: 2rem;
    }

    /* Header */
    h1 {
        color: #1f77e8 !important;
        text-align: center;
        margin-bottom: 2rem;
    }

    /* Info Box */
    .info-box {
        background-color: #e3f2fd !important;
        color: #17365d !important;
        padding: 1.2rem;
        border-radius: 0.7rem;
        border-left: 5px solid #1976d2;
        margin-bottom: 1rem;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.08);
        line-height: 1.7;
    }

    .info-box strong {
        color: #0d47a1 !important;
        font-size: 1.1rem;
    }

    /* Metric Cards */
    [data-testid="stMetric"] {
        background-color: #f0f4f8 !important;
        padding: 1.2rem !important;
        border-radius: 0.7rem !important;
        border: 1px solid #d5e0eb !important;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.08);
    }

    /* Label Metric */
    [data-testid="stMetricLabel"] {
        color: #475569 !important;
    }

    [data-testid="stMetricLabel"] p {
        color: #475569 !important;
        font-weight: 600 !important;
    }

    /* Nilai Metric */
    [data-testid="stMetricValue"] {
        color: #1565c0 !important;
    }

    [data-testid="stMetricValue"] div,
    [data-testid="stMetricValue"] p {
        color: #1565c0 !important;
        font-weight: 700 !important;
    }

    /* Metric Delta jika digunakan */
    [data-testid="stMetricDelta"] {
        color: #475569 !important;
    }
</style>

""", unsafe_allow_html=True)

# ============================================================================
# Cache: Load Model
# ============================================================================
@st.cache_resource
def load_model():
    """Load YOLOv8n model dari checkpoint final."""
    try:
        from ultralytics import YOLO
        model = YOLO(str(MODEL_PATH))
        st.success("✅ Model berhasil dimuat!")
        return model
    except Exception as e:
        st.error(f"❌ Error load model: {e}")
        return None

# ============================================================================
# Fungsi: Run Inferensi
# ============================================================================
def run_inference(model, image_pil, conf_threshold=0.25):
    """
    Jalankan deteksi pada gambar.
    
    Args:
        model: YOLO model
        image_pil: PIL Image
        conf_threshold: confidence threshold (0-1)
    
    Returns:
        dict dengan keys: results, time_ms, num_detections, detections_by_class
    """
    start_time = time.time()
    
    # Convert PIL to numpy (BGR untuk OpenCV/YOLO)
    image_np = np.array(image_pil)
    if len(image_np.shape) == 2:  # Grayscale
        image_np = cv2.cvtColor(image_np, cv2.COLOR_GRAY2BGR)
    elif image_np.shape[2] == 4:  # RGBA
        image_np = cv2.cvtColor(image_np, cv2.COLOR_RGBA2BGR)
    elif image_np.shape[2] == 3:  # RGB
        image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    
    # Inferensi
    try:
        results = model.predict(
            source=image_np,
            imgsz=INFERENCE_CONFIG["img_size"],
            conf=conf_threshold,
            iou=INFERENCE_CONFIG["iou_threshold"],
            device=INFERENCE_CONFIG["device"],
            verbose=False
        )
        inference_time = (time.time() - start_time) * 1000  # ms
        
        # Parse hasil
        result = results[0] if results else None
        
        if result is None or result.boxes is None:
            return {
                "results": result,
                "time_ms": inference_time,
                "num_detections": 0,
                "detections_by_class": {}
            }
        
        # Hitung deteksi per kelas
        detections_by_class = {}
        boxes = result.boxes
        
        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                class_id = int(box.cls[0]) if box.cls is not None else 0
                class_name = CLASS_NAMES.get(class_id, f"Unknown ({class_id})")
                confidence = float(box.conf[0]) if box.conf is not None else 0.0
                
                if class_name not in detections_by_class:
                    detections_by_class[class_name] = []
                detections_by_class[class_name].append({
                    "confidence": confidence,
                    "class_id": class_id
                })
        
        return {
            "results": result,
            "time_ms": inference_time,
            "num_detections": len(boxes) if boxes is not None else 0,
            "detections_by_class": detections_by_class
        }
    
    except Exception as e:
        st.error(f"Error inferensi: {e}")
        return None

# ============================================================================
# Fungsi: Visualisasi dengan Bounding Box
# ============================================================================
def draw_predictions(result, image_pil):
    """
    Gambar bounding box dan label pada gambar.
    
    Args:
        result: YOLO result object
        image_pil: PIL Image asli
    
    Returns:
        PIL Image dengan bounding box
    """
    if result is None or result.boxes is None or len(result.boxes) == 0:
        return image_pil
    
    # Convert PIL ke numpy (BGR)
    image_np = np.array(image_pil)
    if image_np.shape[2] == 3:
        image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    
    # Plot
    image_with_boxes = result.plot()
    
    # Convert kembali ke RGB untuk Streamlit
    image_with_boxes_rgb = cv2.cvtColor(image_with_boxes, cv2.COLOR_BGR2RGB)
    
    return Image.fromarray(image_with_boxes_rgb)

# ============================================================================
# Main App
# ============================================================================
def main():
    # Header
    st.markdown("<h1>🚦 Deteksi Rambu Lalu Lintas Indonesia</h1>", unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-box">
    <strong>Aplikasi Object Detection</strong><br>
    Model: YOLOv8n | Dataset: Roboflow Rambu Lalu Lintas Indonesia (21 kelas)
    </div>
    """, unsafe_allow_html=True)
    
    # Load model
    model = load_model()
    if model is None:
        st.error("Model gagal dimuat. Aplikasi tidak dapat berjalan.")
        return
    
    # Sidebar: Konfigurasi
    with st.sidebar:
        st.header("⚙️ Konfigurasi")
        conf_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.25,
            step=0.05,
            help="Minimum confidence score untuk deteksi dianggap valid"
        )
        
        st.divider()
        st.subheader("ℹ️ Informasi Model")
        st.text("Model: YOLOv8n")
        st.text("Checkpoint: final_best_model.pt")
        st.text("Image Size: 640×640")
        st.text("Jumlah Kelas: 21")
    
    # Tab: Upload Gambar
    tab_upload, tab_info = st.tabs(["📤 Upload & Deteksi", "ℹ️ Panduan"])
    
    with tab_upload:
        # Upload widget
        uploaded_file = st.file_uploader(
            "Upload gambar untuk deteksi",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            help="Format: JPG, PNG, BMP, WebP (max 200MB)"
        )
        
        if uploaded_file is not None:
            # Load dan display gambar asli
            image_pil = Image.open(uploaded_file)
            
            # Validasi ukuran gambar
            if image_pil.size[0] < 32 or image_pil.size[1] < 32:
                st.warning("⚠️ Gambar terlalu kecil (min 32×32). Silakan upload gambar yang lebih besar.")
                return
            
            st.subheader("📸 Gambar Original")
            st.image(image_pil, width='stretch', caption=f"Format: {image_pil.format} | Size: {image_pil.size}")
            
            # Tombol Deteksi
            if st.button("🔍 Jalankan Deteksi", type="primary", use_container_width=True):
                st.info("⏳ Proses deteksi sedang berjalan...")
                
                # Inferensi
                inference_result = run_inference(model, image_pil, conf_threshold)
                
                if inference_result is None:
                    st.error("Error saat inferensi.")
                    return
                
                # Hasil deteksi
                result = inference_result["results"]
                time_ms = inference_result["time_ms"]
                num_detections = inference_result["num_detections"]
                detections_by_class = inference_result["detections_by_class"]
                
                # Display hasil
                st.success("✅ Deteksi selesai!")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("🎯 Objek Terdeteksi", num_detections)
                with col2:
                    st.metric("⏱️ Waktu Inferensi", f"{time_ms:.2f} ms")
                with col3:
                    fps = 1000 / time_ms if time_ms > 0 else 0
                    st.metric("📊 FPS", f"{fps:.1f}")
                
                st.divider()
                
                # Visualisasi dengan bounding box
                st.subheader("🎨 Hasil Deteksi (Bounding Box)")
                image_with_boxes = draw_predictions(result, image_pil)
                st.image(image_with_boxes, width='stretch', caption="Hasil deteksi dengan bounding box")
                
                st.divider()
                
                # Tabel detail deteksi per kelas
                if detections_by_class:
                    st.subheader("📋 Detail Deteksi per Kelas")
                    
                    # Buat data untuk tabel
                    table_data = []
                    for class_name, detections in sorted(detections_by_class.items()):
                        avg_conf = np.mean([d["confidence"] for d in detections])
                        table_data.append({
                            "Kelas": class_name,
                            "Jumlah": len(detections),
                            "Avg Confidence": f"{avg_conf:.3f}"
                        })
                    
                    # Display tabel
                    st.dataframe(
                        table_data,
                        use_container_width=True,
                        hide_index=True
                    )
                    
                    # Visualisasi chart
                    st.subheader("📊 Distribusi Deteksi")
                    chart_data = {
                        name: len(detections)
                        for name, detections in detections_by_class.items()
                    }
                    st.bar_chart(chart_data)
                else:
                    st.warning("⚠️ Tidak ada objek terdeteksi dengan confidence threshold ini.")
    
    with tab_info:
        st.subheader("📖 Panduan Penggunaan")
        st.markdown("""
        ### 1. Upload Gambar
        - Klik tombol "Upload gambar" di tab sebelah
        - Pilih file gambar (JPG, PNG, BMP, WebP)
        - Gambar minimal 32×32 pixel
        
        ### 2. Konfigurasi (Sidebar)
        - **Confidence Threshold**: Minimum score objek dianggap terdeteksi
          - Tinggi (0.7+): Deteksi ketat, hanya objek yakin
          - Rendah (0.2-0.3): Deteksi sensitif, termasuk yang kurang yakin
        
        ### 3. Jalankan Deteksi
        - Klik tombol "Jalankan Deteksi"
        - Tunggu proses selesai (biasanya < 100ms pada GPU)
        
        ### 4. Lihat Hasil
        - **Metrik**: Jumlah objek, waktu inferensi, FPS
        - **Visualisasi**: Gambar dengan bounding box + label confidence
        - **Tabel**: Detail per kelas dengan confidence rata-rata
        - **Chart**: Distribusi objek terdeteksi
        """)
        
        st.divider()
        
        st.subheader("🚦 21 Kelas Rambu yang Dikenali")
        
        # Display kelas dalam 3 kolom
        col1, col2, col3 = st.columns(3)
        
        kelas_list = sorted(CLASS_NAMES.items())
        for idx, (class_id, class_name) in enumerate(kelas_list):
            if idx % 3 == 0:
                col1.text(f"{class_id:2d}. {class_name}")
            elif idx % 3 == 1:
                col2.text(f"{class_id:2d}. {class_name}")
            else:
                col3.text(f"{class_id:2d}. {class_name}")
        
        st.divider()
        
        st.subheader("ℹ️ Informasi Model")
        st.markdown(f"""
        - **Framework**: Ultralytics YOLOv8n
        - **Input Size**: 640×640 pixel
        - **Jumlah Kelas**: 21 rambu lalu lintas Indonesia
        - **Precision (Val)**: 94.85%
        - **Recall (Val)**: 92.86%
        - **mAP@50 (Val)**: 97.98%
        - **mAP@50-95 (Val)**: 83.81%
        - **Model Size**: 6.21 MB
        - **Inference Time**: ~16 ms (GPU Tesla T4)
        - **Dataset**: Roboflow — Rambu Lalu Lintas Indonesia (Lisensi CC BY 4.0)
        """)

if __name__ == "__main__":
    main()
