# Bab 12: Neural Network: Multi-Layer Perception (MLP) dengan Keras/Tensorflow
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/revdumpp/praktikum-ML/blob/main/Bab-12/Bab_12_Neural_Network.ipynb)

## Deskripsi
Praktikum ini membahas **Multi-Layer Perceptron (MLP)** menggunakan TensorFlow/Keras Sequential API (mulai sub-bab 12.13) pada dataset **Digits** (klasifikasi angka 0–9), dilengkapi studi kasus *churn* telekomunikasi (12.11) dan perhitungan *forward pass* ReLU (12.12, $z = -0{,}06 \rightarrow a = 0$). Fokusnya mencakup regularisasi (`Dropout`, *early stopping*) serta *trade-off* akurasi vs biaya komputasi dibanding Random Forest.

## Materi yang Dipelajari
* **Data & Scaling:** memuat `load_digits()`, *stratified split* (`test_size=0.2`), dan `StandardScaler` (`fit_transform` di *train*, `transform` di *test*).
* **Arsitektur & Pelatihan:** `Dense(64, relu)` → `Dropout(0.3)` → `Dense(32, relu)` → `Dense(10, softmax)`, di-compile dengan Adam dan `sparse_categorical_crossentropy`, dilatih 50 epoch (`validation_split=0.2`).
* **Evaluasi & Kurva:** `model.evaluate` pada data uji serta grafik perbandingan *training loss* dan *validation loss* per epoch.

## Alur Praktikum
`12.1` Persiapan Library → `12.2` Import Dataset Digits → `12.3` StandardScaler → `12.4` Training MLP (Keras) → `12.5` Evaluasi → `12.6` Kurva Loss → `12.13.1` Interpretasi.

## Interpretasi Hasil
Jika *validation loss* mulai naik saat *training loss* terus turun, terapkan *early stopping* atau regularisasi tambahan seperti *dropout*. Bandingkan pula akurasi akhirnya dengan Random Forest untuk menilai apakah kenaikan performa sepadan dengan waktu latih dan *tuning*.

## Tools
Python, Google Colab / Jupyter Notebook, NumPy, Matplotlib, TensorFlow / Keras, Scikit-learn.

## Tujuan Pembelajaran
* Memahami *forward pass*, aktivasi ReLU/Sigmoid/Softmax, serta arsitektur MLP dengan Keras Sequential API.
* Menerapkan `StandardScaler`, `Dropout`, optimizer Adam, dan *sparse categorical crossentropy* untuk mencegah *overfitting*.
* Membaca kurva *loss* dan mengevaluasi *trade-off* kompleksitas model terhadap biaya komputasi.
