# Bab 8: Support Vector Machine (SVM): Hyperlane, Margin, dan Kernel Trick

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/revdumpp/praktikum-ML/blob/main/Bab-08/Bab_8_SVM.ipynb)

## Deskripsi
Praktikum ini membahas **Support Vector Machine (SVM)** dan *hyperparameter tuning* (mulai sub-bab 8.10) pada dataset **Breast Cancer**, mulai dari konsep *hyperplane*, margin, dan *support vector* (termasuk contoh perhitungan margin 0.894 pada sub-bab 8.9) hingga pencarian `C`, `gamma`, dan `kernel` menggunakan `GridSearchCV` di dalam `Pipeline`.

## Materi yang Dipelajari
* **Data & Pipeline:** memuat `load_breast_cancer(as_frame=True)`, *stratified split* (`test_size=0.2`), lalu menyatukan `StandardScaler` dan `SVC` dalam `Pipeline`.
* **Tuning & Evaluasi:** `GridSearchCV` (`cv=5`, `scoring="f1"`, `n_jobs=-1`) atas `C` `[0.1, 1, 10, 100]`, `gamma` `[0.001, 0.01, 0.1, 1]`, dan `kernel` `["rbf", "linear"]`, dilanjutkan evaluasi akurasi serta `classification_report`.
* **Visualisasi:** *heatmap* F1-Score dari `cv_results_` (*pivot table*) untuk memetakan wilayah kombinasi `C` dan `gamma` terbaik.

## Alur Praktikum
`8.1` Persiapan Library → `8.2` Import Dataset → `8.3` Pipeline Scaling + SVM → `8.4` GridSearchCV → `8.5` Evaluasi Terbaik → `8.6` Heatmap C vs Gamma → `8.10.1` Interpretasi → `8.11` Latihan.

## Interpretasi Hasil
*Heatmap* `GridSearchCV` memperlihatkan area puncak F1-Score pada rentang `C` dan `gamma` tertentu, sementara nilai yang terlalu ekstrem cenderung menurunkan performa akibat *overfitting* atau *underfitting*.

## Tools
Python, Google Colab / Jupyter Notebook, Pandas, NumPy, Matplotlib, Scikit-learn.

## Tujuan Pembelajaran
* Memahami *hyperplane*, margin, *support vector*, serta pentingnya *scaling* pada SVM.
* Melakukan *tuning* `C`, `gamma`, dan `kernel` memakai `GridSearchCV` serta membaca *heatmap* hasilnya.
* Mengevaluasi model terbaik dan membandingkan karakter kernel pada klasifikasi.
