# Bab 6: K-Nearest Neighbors (KNN) dan Naive Bayes Classifier

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/revdumpp/praktikum-ML/blob/main/Bab-06/Bab_6_KNN.ipynb)

## Deskripsi
Praktikum ini membahas perbandingan **K-Nearest Neighbors (KNN)** dan **Naive Bayes** (mulai sub-bab 6.16) pada dataset **Wine**, mulai dari sensitivitas jarak dan *scaling* pada KNN hingga probabilitas serta independensi fitur pada Naive Bayes. Dilengkapi pula latihan perbandingan waktu komputasi pada dataset Breast Cancer dan klasifikasi teks memakai Multinomial Naive Bayes.

## Materi yang Dipelajari
* **Data & Scaling:** memuat `load_wine(as_frame=True)`, *stratified split*, lalu `StandardScaler` khusus KNN (Naive Bayes dilatih pada data asli).
* **Model & Evaluasi:** membandingkan `KNeighborsClassifier(n_neighbors=5, weights='distance')` dan `GaussianNB()` lewat `accuracy_score`, ditambah kurva sensitivitas nilai `k` dari 1–20.
* **Latihan Tambahan:** komparasi akurasi serta waktu latih/prediksi KNN vs Naive Bayes pada Breast Cancer dan eksperimen Multinomial Naive Bayes untuk teks.

## Alur Praktikum
`6.1` Persiapan Library → `6.2` Import Dataset Wine → `6.3` Scaling (KNN) → `6.4` Training KNN & Naive Bayes → `6.5` Evaluasi → `6.6` Visualisasi Nilai k → `6.16.1` Interpretasi → `6.17` Latihan.

## Interpretasi Hasil
Kurva akurasi terhadap `k` umumnya naik-turun: `k` terlalu kecil rawan *overfitting*/*noise*, sedangkan `k` terlalu besar mengarah ke *underfitting*. KNN butuh *scaling* dan komputasi prediksi lebih berat dibanding Naive Bayes yang jauh lebih cepat melatih maupun memprediksi.

## Tools
Python, Google Colab / Jupyter Notebook, NumPy, Matplotlib, Scikit-learn.

## Tujuan Pembelajaran
* Memahami perbedaan mekanisme KNN (berbasis jarak) dan Naive Bayes (berbasis probabilitas).
* Menerapkan *scaling* yang tepat serta mengevaluasi pengaruh `k` pada KNN.
* Membandingkan performa/waktu komputasi model dan menerapkan Multinomial Naive Bayes pada teks.
