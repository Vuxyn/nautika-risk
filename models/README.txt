Letakkan file model .keras tambahan dari Google Drive di folder ini
(misalnya exp3_indonesia_best.keras atau cnn_exp3_best.keras).

Setiap file .keras 1D-CNN (Exp 1, Exp 2, Exp 3 Zero-Shot, maupun Exp 3 Fine-Tuned)
akan otomatis terdeteksi di dropdown "Pilih Model Lokal" pada aplikasi Streamlit
tanpa perlu menginstall TensorFlow.

Model hybrid SOM+1D-CNN (som_cnn_exp*_best.keras) butuh file pendamping
som_weights.npy di folder ini juga. Aplikasi otomatis menerapkan transformasi
SOM sebelum prediksi: 3 fitur skala (wvht, wspd, pres) + one-hot 9 cluster
SOM grid 3x3 = 12 channel, sesuai notebooks_modular/02_Model_SOM_CNN.ipynb.
Tanpa som_weights.npy, model hybrid tidak bisa dimuat.
