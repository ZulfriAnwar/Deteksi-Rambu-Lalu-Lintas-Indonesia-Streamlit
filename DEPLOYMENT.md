# Deployment ke Streamlit Cloud

## Prasyarat
1. GitHub account
2. Streamlit Cloud account (free: streamlit.io/cloud)

## Langkah-langkah

### 1. Push Folder ke GitHub

```bash
# Dari folder app/
git init
git add .
git commit -m "Initial commit: Streamlit Object Detection App"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/rambu-detector.git
git push -u origin main
```

Pastikan `.gitignore` sudah ada agar tidak upload file besar yang tidak perlu.

### 2. Deploy ke Streamlit Cloud

1. Buka https://streamlit.io/cloud
2. Klik tombol **"New app"**
3. Login dengan GitHub
4. Pilih repository: `rambu-detector`
5. Set branch: `main`
6. Set main file path: `app.py`
7. Klik **"Deploy"**

### 3. Konfigurasi (Opsional)

Jika ingin menggunakan CPU saja pada Streamlit Cloud (lebih hemat resources):

Edit `config.py` sebelum push:
```python
INFERENCE_CONFIG = {
    "device": "cpu"  # Streamlit Cloud biasanya CPU-only
}
```

## Catatan Penting

✅ **Model sudah lokal** di `app/models/final_best_model.pt` (6.3 MB)  
✅ **requirements.txt diupdate** dengan versi yang kompatibel  
✅ **.gitignore buat exception** untuk model (`!models/final_best_model.pt`)  

⚠️ **Ukuran repository** harus < 1 GB (Streamlit Cloud limit)

## Status Aplikasi Setelah Deploy

- URL contoh: `https://<username>-rambu-detector.streamlit.app`
- Load time pertama: ~30-60 detik (model di-load ke memory)
- Inferensi: ~50-100 ms per gambar (CPU) atau ~16 ms (GPU jika tersedia)

## Troubleshooting di Streamlit Cloud

### Error: "ModuleNotFoundError: No module named 'ultralytics'"
✓ Sudah tercakup di requirements.txt

### Error: "Model tidak ditemukan"
✓ Model sudah lokal di folder, tidak perlu download ulang

### Aplikasi lambat
- CPU inference di Streamlit Cloud relatif lambat
- Upgrade ke Streamlit Deployment Manager atau gunakan API endpoint lain

### Upload gambar tidak bekerja
- Pastikan format file: JPG, PNG, BMP, WebP
- Ukuran file < 200 MB (konfigurasi di config.toml)

## Alternatif Deployment

Jika tidak ingin gunakan Streamlit Cloud, bisa deploy ke:

### A. Hugging Face Spaces
```bash
# 1. Buat space baru di huggingface.co/spaces
# 2. Pilih SDK: Streamlit
# 3. Push folder app/ ke repo HF
```

### B. Docker + Render.com
```bash
# Render.com support Docker dan free tier tersedia
# Deploy menggunakan Dockerfile yang sudah disiapkan
```

### C. Local Server (On-Premise)
```bash
streamlit run app.py --server.port 8501 --server.address 0.0.0.0
# Akses: http://<server-ip>:8501
```

## Checklist Sebelum Deploy

- [ ] Model ada di `app/models/final_best_model.pt`
- [ ] `requirements.txt` menggunakan versi kompatibel
- [ ] `.gitignore` sudah ada
- [ ] `config.py` path model benar (lokal, bukan relative path panjang)
- [ ] `app.py` tidak ada hardcoded API key / credential
- [ ] `README.md` sudah lengkap
- [ ] Repo di-push ke GitHub (`main` branch)
- [ ] GitHub credentials valid

---

**Aplikasi siap untuk deployment!** 🚀
