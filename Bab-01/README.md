# Bab 1: Konsep Dasar Machine Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/revdumpp/praktikum-ML/blob/main/Bab-01/Bab_1_Konsep_Dasar.ipynb)

## Deskripsi
Praktikum ini memperkenalkan alur kerja *machine learning* *end-to-end* paling dasar menggunakan Python di Google Colab, mulai dari pemuatan data, *preprocessing* awal, pelatihan, evaluasi, hingga visualisasi. Contoh kasus memakai dataset **Iris** (Scikit-learn) dan model **K-Nearest Neighbors (KNN)** (`n_neighbors=3`) sebagai dasar sebelum masuk ke detail *tuning* dan mekanisme KNN di bab berikutnya.

## Materi yang Dipelajari
* **Persiapan & Data:** impor library, pemuatan dataset Iris ke DataFrame, dan pemisahan fitur (X) serta label (y).
* **Pelatihan & Evaluasi:** *train-test split*, pelatihan `KNeighborsClassifier`, dan perhitungan `accuracy_score`.
* **Visualisasi:** *scatter plot* sebaran panjang dan lebar petal antar kelas spesies.

## Alur Praktikum
`1.1` Persiapan Library → `1.2` Import Dataset Iris → `1.3` Preprocessing Awal → `1.4` Training KNN → `1.5` Evaluasi → `1.6` Visualisasi.

## Interpretasi Hasil
Ketiga kelas bunga iris membentuk kelompok yang cukup terpisah pada fitur panjang dan lebar petal, sehingga model KNN sederhana umumnya memperoleh akurasi di atas 90% sekaligus menegaskan pola dasar alur ML untuk bab lanjutan.

## Tools
Python, Google Colab / Jupyter Notebook, Pandas, NumPy, Matplotlib, Scikit-learn.

## Tujuan Pembelajaran
* Memahami alur dasar *machine learning* serta memuat dan membagi data latih/uji.
* Melatih dan mengevaluasi klasifikasi sederhana menggunakan KNN.
* Membaca pola pemisahan kelas dari visualisasi fitur.
