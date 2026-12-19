# Bab 9: Ensemble Learning: Random Forest, Bagging, dan Boosting

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/revdumpp/praktikum-ML/blob/main/Bab-09/Bab_9_Ensemble_Learning.ipynb)

## Deskripsi
Praktikum ini membahas **Ensemble Learning** (mulai sub-bab 9.11) pada dataset **Wine**, membandingkan **Decision Tree** tunggal dengan pendekatan *bagging* (**Random Forest**) serta *boosting* (**AdaBoost** dan **Gradient Boosting**). Termasuk dasar teoritis **Out-of-Bag (OOB)** (~36,8% data tidak terpilih pada satu *bootstrap sample*, mengacu pada $(1 - 1/n)^n \approx e^{-1}$) sebagai validasi tambahan.

## Materi yang Dipelajari
* **Data & Pembagian:** memuat `load_wine(as_frame=True)` dan *stratified split* (`test_size=0.2`).
* **Model & Evaluasi:** melatih `RandomForestClassifier(n_estimators=300, oob_score=True)`, `AdaBoostClassifier(n_estimators=100)`, `GradientBoostingClassifier(n_estimators=100, learning_rate=0.1)`, dan `DecisionTreeClassifier()`, lalu membandingkan OOB Score serta akurasi *test*.
* **Visualisasi:** *horizontal bar chart* **Feature Importance** untuk 8 fitur terpenting dari Random Forest.

## Alur Praktikum
`9.1` Persiapan Library → `9.2` Import Dataset Wine → `9.3` Training Model → `9.4` Evaluasi → `9.5` Visualisasi Feature Importance → `9.11.1` Interpretasi.

## Interpretasi Hasil
Model *ensemble* umumnya lebih akurat dan stabil dibanding Decision Tree tunggal, sementara OOB Score pada Random Forest menjadi pembanding langsung akurasi *test* untuk memastikan tidak terjadi *overfitting* signifikan.

## Tools
Python, Google Colab / Jupyter Notebook, Pandas, NumPy, Matplotlib, Scikit-learn.

## Tujuan Pembelajaran
* Memahami konsep *ensemble*, *bagging*, *boosting*, *bootstrap sample*, dan OOB Score.
* Melatih serta membandingkan Random Forest, AdaBoost, Gradient Boosting, dan Decision Tree tunggal.
* Membaca **Feature Importance** untuk mengidentifikasi fitur paling berpengaruh.
