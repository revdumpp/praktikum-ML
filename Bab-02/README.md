# Bab 2: Workflow Machine Learning, CRISP-DM, dan Diagnosis Bias-Variance

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/revdumpp/praktikum-ML/blob/main/Bab-02/Bab_2_Workflow_ML.ipynb)

## Deskripsi
Praktikum ini membahas alur proyek *machine learning* menggunakan metodologi **CRISP-DM** dan diagnosis **bias-variance** (*underfitting* vs *overfitting*). Pengujian dilakukan pada dataset sintetis (`make_classification`) menggunakan **Decision Tree** untuk mengamati pengaruh kompleksitas model terhadap skor *training* dan validasi.

## Materi yang Dipelajari
* **CRISP-DM & Data:** tahapan proyek ML, impor library, dan pembuatan dataset sintetis.
* **Stratified Split:** pembagian data latih/uji dengan `stratify=y` agar proporsi kelas seimbang.
* **Learning Curve & Evaluasi:** pelatihan Decision Tree, analisis grafik *learning curve*, dan diagnosis bias-variance.

## Alur Praktikum
`2.1` Persiapan Library → `2.2` Dataset Sintetis → `2.3` Stratified Split → `2.4` Training & Learning Curve → `2.5` Evaluasi → `2.6` Visualisasi.

## Interpretasi Hasil
Skor *training* dan validasi yang sama-sama rendah menandakan *underfitting* (bias tinggi), sedangkan *gap* besar dengan skor *training* jauh lebih tinggi menandakan *overfitting* (variance tinggi). Pada Decision Tree, *overfitting* dapat dikurangi dengan membatasi `max_depth` agar model mampu melakukan generalisasi.

## Tools
Python, Google Colab / Jupyter Notebook, Pandas, NumPy, Matplotlib, Scikit-learn.

## Tujuan Pembelajaran
* Memahami tahapan CRISP-DM dan *stratified split*.
* Membuat dan membaca *learning curve* pada Decision Tree.
* Mendiagnosis *underfitting*/*overfitting* dan menentukan perbaikan model.
