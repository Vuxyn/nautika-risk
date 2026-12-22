# NAUTIKA - Sistem Peringatan Dini & Rekomendasi Kelayakan Pelayaran

**Judul Penelitian:** Integrasi Kohonen Self-Organizing Map sebagai Pembentuk Fitur Risiko pada 1D-CNN untuk Prediksi Risiko Kondisi Pelayaran

## Anggota Kelompok 2

| No | Nama | NIM |
|---:|---|---|
| 1 | I Kadek Mahesa Permana Putra | F1D02410052 |
| 2 | Jasmine Aulia Santoso | F1D02410010 |
| 3 | Yusri Abdi | F1D02310098 |
| 4 | Umam Alparizi | F1D02310141 |

## Ringkasan Proyek

NAUTIKA adalah prototipe sistem peringatan dini dan rekomendasi kelayakan pelayaran 1 jam ke depan (`t+1`) berbasis **1D-CNN** dan **Hybrid Kohonen SOM + 1D-CNN** dengan label risiko BMKG (`Aman`, `Waspada`, `Bahaya`).

Aplikasi web Streamlit pada repository ini terhubung langsung ke **Open-Meteo Marine & Weather API** (live) untuk mengambil deret waktu 24 jam terakhir (`wvht`, `wspd`, `pres`), serta memiliki **auto-fallback offline** menggunakan dataset **ECMWF Indonesia Januari 2026**.

## Fitur Aplikasi Streamlit

- **Prediksi Klik-Langsung di Peta**: Klik titik perairan mana saja di peta interaktif Indonesia (Folium/Leaflet) untuk langsung memprediksi risiko pelayaran 1 jam ke depan di koordinat tersebut, atau pilih dari 11 pelabuhan utama Indonesia.
- **Rekomendasi Kelayakan Berlayar per Jenis Kapal**: Menerjemahkan probabilitas risiko model Deep Learning ke panduan operasional untuk Perahu Nelayan, Kapal Tongkang, Kapal Feri, dan Kapal Kargo/Besar sesuai standar BMKG.
- **Threshold Keselamatan Konservatif**: Slider opsional `P(Bahaya)` untuk menekan risiko *false negative* pada kondisi berbahaya.
- **Inferensi Ringan Tanpa TensorFlow**: Menggunakan [numpy_keras_runner.py](numpy_keras_runner.py) (NumPy + `h5py`) yang identik secara numerik dengan Keras/TensorFlow (`max abs diff < 1e-6`), hemat RAM (< 100 MB), dan mendukung upload file `.keras` tambahan (Exp 1, Exp 2, Exp 3).

## Struktur Repository

- `app.py` - aplikasi utama Streamlit (siap deploy di Streamlit Community Cloud)
- `maritime_service.py` - pengambilan data live Open-Meteo, fallback offline, dan layer rekomendasi kapal BMKG
- `numpy_keras_runner.py` - mesin inferensi ringan NumPy + `h5py` untuk model Keras 3 1D-CNN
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

1. Push repository ini ke GitHub (`Vuxyn/nautika-risk`).
2. Buka https://share.streamlit.io -> klik **Create app**.
3. Pilih repository `Vuxyn/nautika-risk`, branch `main`, dan isi **Main file path**: `app.py`.
4. Klik **Deploy**.
