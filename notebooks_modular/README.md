# Notebook Modular - Prediksi Risiko Kondisi Pelayaran

Notebook di folder ini memecah alur eksperimen agar preprocessing cukup dijalankan sekali, lalu tiap model dan evaluasi dapat dijalankan secara terpisah.

## Daftar File Utama

- `Dokumentasi_Proyek.ipynb` - judul, daftar kelompok, latar belakang, tabel SOTA, arsitektur, metodologi, struktur notebook, dan daftar pustaka.
1. `00_Preprocessing_NOAA_BMKG.ipynb` - cleaning, split kronologis 70/15/15, 5 stasiun NOAA NDBC, label BMKG, scaling, sliding window 24 jam (`t+1`), dan baseline Persistence.
2. `01_Model_1D_CNN.ipynb` - 3 eksperimen Base 1D-CNN (Baseline, Tuned #1, Tuned #2).
3. `02_Model_SOM_CNN.ipynb` - Hybrid Kohonen SOM 3x3 + 1D-CNN (dengan cache `som_bmus.npz`).
4. `03_Model_XGBoost.ipynb` - XGBoost pada window flatten `(N, 72)`.
5. `04_Evaluasi_Perbandingan.ipynb` - tabel perbandingan, grafik, confusion matrix semua model, dan analisis per stasiun/bulan.
6. `05_Visualisasi_Figur.ipynb` - kumpulan figur siap pakai untuk laporan/PPT.
7. `06_FineTuning_Indonesia_Exp3.ipynb` - uji zero-shot dan fine-tuning bertahap model 1D-CNN Exp 3 pada dataset perairan Indonesia (`dataset_indonesia/`: Januari 2024 train, 2025 validasi, 2026 test).

## Cara Pakai

1. Upload isi folder ini ke `MyDrive/Deep Learning - Grup 2/modular`.
2. Jalankan `00_Preprocessing_NOAA_BMKG.ipynb` terlebih dahulu.
3. Jalankan `01`, `02`, dan `03` secara terpisah.
4. Jalankan `04_Evaluasi_Perbandingan.ipynb` dan `05_Visualisasi_Figur.ipynb` untuk evaluasi dan figur, serta `06_FineTuning_Indonesia_Exp3.ipynb` untuk adaptasi domain perairan Indonesia.

Catatan: Jika menjalankan `03_Model_XGBoost.ipynb` tanpa GPU, ubah `device="cuda"` menjadi `device="cpu"`.
