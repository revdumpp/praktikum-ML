# Bab 14: Mini Project end-to-end: Komparasi Model, Tuning, dan Deployment

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/revdumpp/praktikum-ML/blob/main/Mini-Project-Update/notebooks/eksperimenDepresi.ipynb)
[![Laporan PDF](https://img.shields.io/badge/Laporan-PDF-red?logo=adobeacrobatreader&logoColor=white)](Laporan%20Mini%20Project.pdf)
[![Web App](https://img.shields.io/badge/Web%20App-MINDX%20Scanner-2ea44f?logo=streamlit&logoColor=white)](https://mindx-depresi.streamlit.app/)

## Deskripsi
Proyek akhir praktikum **MINDX (Depression Scanner)** membangun alur *machine learning* end-to-end untuk skrining awal risiko depresi mahasiswa berbasis 10 parameter akademik, gaya hidup, dan kebiasaan harian—mulai dari eksplorasi data, rekayasa fitur bebas *leakage* (`fe_sleep_hours`, `fe_total_stress`, rasio tidur, dan *flag* biner), komparasi serta *tuning* model dengan seleksi terbaik **SVM (RBF)**, hingga antarmuka web Streamlit dua tab (`Prediksi Risiko` dan `Info Data & Alur Model`).

## Ringkasan Isi
- **Notebook Eksperimen:** `Mini-Project-Update/notebooks/eksperimenDepresi.ipynb` (alur *preprocessing*, rekayasa fitur, *tuning* hyperparameter, komparasi model, dan penyimpanan artefak terbaik).
- **Pipeline & Artefak Model:** `Mini-Project-Update/ml_pipeline.py` (`DepressionStudentFeatureEngineer`, `IQRClipper`) dan `Mini-Project-Update/models/model_depresi_student_best.joblib`.
- **Laporan Ilmiah:** `Mini-Project-Update/Laporan Mini Project.pdf` (latar belakang, tujuan, rumusan masalah bisnis, metodologi, hasil evaluasi ROC/PR/Confusion Matrix, dan analisis kesalahan).
- **Aplikasi & Dataset:** `Mini-Project-Update/app.py`, aset antarmuka (`assets/style.css`, `assets/Logo.png`, `assets/evaluasi_depresi_student.png`), serta `Mini-Project-Update/data/Depression_Student_Dataset.csv`.

## Akses Cepat untuk Penilai
- **Coba langsung di browser:** klik badge **Web App** di atas untuk menguji form skrining risiko **MINDX** (hasil bersifat estimasi awal, bukan diagnosis medis).
- **Reproduksi eksperimen:** klik **Open in Colab** untuk menjalankan ulang pelatihan, validasi, dan evaluasi model **SVM (RBF)**.
