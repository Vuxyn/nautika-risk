# NAUTIKA - Sistem Peringatan Dini & Rekomendasi Kelayakan Pelayaran

Proyek Deep Learning Kelompok 2: prediksi risiko kondisi pelayaran 1 jam ke depan (`t+1`) berbasis **1D-CNN** dan **Hybrid Kohonen SOM + 1D-CNN** dengan label risiko BMKG (`Aman`, `Waspada`, `Bahaya`), dilengkapi aplikasi web interaktif **Streamlit** yang terhubung ke **Open-Meteo Marine & Weather API** (live) serta fallback offline dataset **ECMWF Indonesia Januari 2026**.

## Struktur Repository

- `app.py` - aplikasi utama Streamlit (siap deploy di Streamlit Community Cloud)
- `maritime_service.py` - pengambilan data live Open-Meteo, fallback offline, dan layer rekomendasi kapal BMKG
- `numpy_keras_runner.py` - mesin inferensi ringan NumPy + `h5py` untuk model Keras 3 1D-CNN (tanpa perlu TensorFlow di server cloud, identik dengan Keras dengan selisih `< 1e-6`)
- `requirements.txt` - dependency ringan untuk cloud
- `.streamlit/config.toml` - tema dan konfigurasi Streamlit
- `exp2_model/` - bobot model default 1D-CNN Exp 2 (Tuned #1, 29.571 parameter)
- `models/` - tempat menaruh file model `.keras` tambahan dari Google Colab/Drive (misal `exp3_indonesia_best.keras`)
- `notebooks_modular/` - notebook pipeline utama proyek (`Dokumentasi_Proyek`, `00` sampai `06`) dan `dataset_indonesia/` (ECMWF Januari 2024, 2025, 2026)

## Menjalankan Lokal

```powershell
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud

1. Push repository ini ke GitHub.
2. Buka https://share.streamlit.io -> klik **Create app**.
3. Pilih repository GitHub Anda, branch `main`, dan isi **Main file path**: `app.py`.
4. Klik **Deploy**.
