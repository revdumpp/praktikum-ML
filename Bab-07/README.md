# Bab 7: Evaluasi Model: Confusion Matrix, Precision-Recall, ROC-AUC, dan Stratified K-Fold CV

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/revdumpp/praktikum-ML/blob/main/Bab-07/Bab_7_Evaluasi_Model.ipynb)

## Deskripsi
Praktikum ini membahas evaluasi model klasifikasi di luar akurasi (mulai sub-bab 7.12) memakai dataset sintetis (`make_classification`, 1000 data, 10 fitur, rasio 70:30) dan **Logistic Regression**. Fokusnya mencakup pembacaan *trade-off* metrik, *confusion matrix*, kurva ROC-AUC, serta validasi silang **Stratified k-Fold** (`n_splits=5`) agar estimasi performa lebih stabil.

## Materi yang Dipelajari
* **Data & Pelatihan:** pembuatan dataset sintetis, *stratified split*, pelatihan `LogisticRegression`, dan ekstraksi prediksi kelas (`y_pred`) serta probabilitas (`y_proba`).
* **Metrik & Validasi:** *confusion matrix*, Precision, Recall, F1-Score, *classification report*, dan `StratifiedKFold` dengan *scoring* `f1`.
* **Visualisasi:** kurva ROC (FPR vs TPR) beserta nilai AUC dan garis pembanding model acak.

## Alur Praktikum
`7.1` Persiapan Library → `7.2` Import Dataset → `7.3` Preprocessing & Training → `7.4` Evaluasi & Cross-Validation → `7.5` Visualisasi ROC Curve.

## Interpretasi Hasil
Nilai AUC yang tinggi (mendekati 1) menunjukkan model mampu memisahkan kelas positif dan negatif dengan baik pada berbagai *threshold*. Standar deviasi F1-Score yang kecil pada hasil Stratified k-Fold CV menandakan performa stabil dan tidak bergantung pada satu pembagian data saja—semakin kecil standar deviasinya, semakin dapat diandalkan estimasi performa model.

## Tools
Python, Google Colab / Jupyter Notebook, NumPy, Matplotlib, Scikit-learn.

## Tujuan Pembelajaran
* Memahami keterbatasan akurasi serta membaca *confusion matrix* dan *classification report*.
* Menghitung Precision, Recall, F1-Score, dan ROC-AUC dari probabilitas prediksi.
* Menerapkan *Stratified k-Fold Cross-Validation* dan memilih metrik sesuai karakter data.
