# Bab 4: Feature Engineering: Konstruksi, Seleksi Fitur, dan Pipeline Scikit-Learn

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/revdumpp/praktikum-ML/blob/main/Bab-04/Bab_4_Feature_Engineering.ipynb)

## Deskripsi
Praktikum ini membahas **Feature Engineering** dan penyusunan **Pipeline** *end-to-end* (mulai sub-bab 4.10) untuk data campuran numerik, kategorikal, dan ordinal menggunakan `ColumnTransformer` serta `Pipeline`. Contoh kasus memakai dataset sintetis properti (500 data) dan **Random Forest Regressor** untuk memprediksi harga rumah, ditambah latihan seleksi fitur dan *pipeline* klasifikasi pada dataset Titanic.

## Materi yang Dipelajari
* **Feature Construction & Preprocessing:** membuat fitur `rasio_kamar_per_luas`, lalu memproses kolom numerik (median + `StandardScaler`), kategorikal (`most_frequent` + `OneHotEncoder`), dan ordinal (`OrdinalEncoder` sesuai urutan kondisi bangunan).
* **Pipeline Regresi & Evaluasi:** membungkus preprocessing dan `RandomForestRegressor(n_estimators=200)` dalam satu `Pipeline`, lalu mengevaluasi dengan **R2 Score** dan *scatter plot* prediksi vs aktual.
* **Latihan Seleksi Fitur & Klasifikasi:** membandingkan `SelectKBest` (Filter), `RFE` (Wrapper), dan `Lasso` (Embedded), serta membangun *pipeline* Titanic (`age`, `fare`, `sex`, `embarked`).

## Alur Praktikum
`4.1` Persiapan Library → `4.2` Dataset Properti → `4.11` Feature Construction & ColumnTransformer → `4.12` Training Pipeline → `4.13` Evaluasi R2 → `4.14` Visualisasi → `4.15` Interpretasi → `4.16` Latihan.

## Interpretasi Hasil
Menyatukan imputasi, *scaling*, *encoding*, dan model dalam satu `Pipeline` memungkinkan prediksi data baru lewat `pipeline.predict(data_baru)` tanpa menulis ulang preprocessing manual, sehingga risiko *data leakage* dan inkonsistensi saat *deployment* jauh berkurang.

## Tools
Python, Google Colab / Jupyter Notebook, Pandas, NumPy, Matplotlib, Scikit-learn, Seaborn.

## Tujuan Pembelajaran
* Membangun fitur turunan dan menangani data campuran dengan `ColumnTransformer` serta `Pipeline`.
* Melatih dan mengevaluasi regresi `RandomForestRegressor` memakai R2 Score dan *scatter plot*.
* Membandingkan metode *feature selection* (Filter, Wrapper, Embedded) dan merancang *pipeline* klasifikasi.
