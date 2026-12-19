# Bab 1: Konsep Dasar Machine Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/revdumpp/praktikum-ML/blob/main/Bab-01/Bab_1_Konsep_Dasar.ipynb)

## Deskripsi
Folder ini berisi praktikum Bab 1 Mata Kuliah Machine Learning mengenai alur kerja ML *end-to-end* paling dasar menggunakan Python di Google Colab. Fokusnya adalah mengenalkan siklus pemuatan data, eksplorasi awal, *train-test split*, pelatihan, evaluasi, dan visualisasi memakai dataset **Iris** dari Scikit-learn serta model **K-Nearest Neighbors (KNN)** (`n_neighbors=3`) sebelum masuk ke detail *preprocessing*, *tuning*, dan mekanisme KNN di bab berikutnya.

## Ringkasan Alur & Materi
* **Data & Eksplorasi:** memuat `pandas`, `numpy`, `matplotlib`, dan `scikit-learn`, mengambil dataset Iris (`load_iris()`), lalu memisahkan fitur (X) dan label (y) antar 3 kelas spesies.
* **Latih & Evaluasi:** membagi data latih/uji, melatih `KNeighborsClassifier`, menghitung `accuracy_score`, dan memvisualisasikan *scatter plot* panjang–lebar petal.
* **Interpretasi Hasil:** kelompok spesies cukup terpisah pada fitur petal sehingga KNN sederhana umumnya mencapai akurasi >90%, sekaligus menjadi pola dasar untuk bab-bab lanjutan.

## Tools & Capaian
* **Tools:** Python, Google Colab / Jupyter Notebook, Pandas, NumPy, Matplotlib, Scikit-learn.
* **Capaian:** memahami alur dasar ML, *splitting* dan evaluasi klasifikasi sederhana, serta membaca pola sebaran fitur.
