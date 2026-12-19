# Bab 3: Data Preparation Lanjutan: Missing Values, Outlier, dan Imbalanced Data

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/revdumpp/praktikum-ML/blob/main/Bab-03/Bab_3_Data_Preparation.ipynb)

## Deskripsi
Praktikum ini membahas penanganan tiga masalah utama pada *preprocessing* data—*missing value*, *outlier*, dan *imbalanced data*—menggunakan dataset sintetis (`make_classification`, 2000 data, 8 fitur, rasio kelas 95:5 dengan simulasi *missing value* 5%). Perbandingan performa dilakukan memakai **Logistic Regression** antara baseline dan penerapan **SMOTE** (khusus pada data *training* untuk mencegah *data leakage*).

## Materi yang Dipelajari
* **Missing Value & Outlier:** imputasi fitur kosong dengan `KNNImputer` (`n_neighbors=5`) dan deteksi pencilan memakai `IsolationForest` (`contamination=0.02`).
* **Imbalance & Evaluasi:** *stratified split*, penyeimbangan kelas dengan `SMOTE` serta latihan *undersampling*, lalu perbandingan akurasi, F1-Score, dan *classification report*.
* **Visualisasi:** *bar chart* distribusi kelas sebelum dan sesudah SMOTE.

## Alur Praktikum
`3.1` Persiapan Library → `3.2` Dataset Imbalanced → `3.3` KNN Imputer & Isolation Forest → `3.4` Training (Baseline vs SMOTE) → `3.5` Evaluasi → `3.6` Visualisasi → `3.7` Latihan Undersampling.

## Interpretasi Hasil
Model dengan **SMOTE** umumnya mencatat F1-Score jauh lebih tinggi dibanding baseline yang cenderung bias ke kelas mayoritas meski akurasinya tampak mirip atau sedikit lebih tinggi. Ini menegaskan akurasi saja tidak cukup untuk data timpang, sekaligus menyeimbangkan sebaran kelas *training* lewat data sintetis.

## Tools
Python, Google Colab / Jupyter Notebook, Pandas, NumPy, Matplotlib, Scikit-learn, Imbalanced-learn.

## Tujuan Pembelajaran
* Melakukan imputasi *missing value* dan deteksi *outlier* sebelum pemodelan.
* Menerapkan SMOTE (hanya pada *training*) dan *undersampling* secara aman tanpa *data leakage*.
* Membandingkan model *imbalanced* menggunakan akurasi dan F1-Score.
