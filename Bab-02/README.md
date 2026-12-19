# Bab 2: Workflow Machine Learning, CRISP-DM, dan Diagnosis Bias-Variance

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/revdumpp/praktikum-ML/blob/main/Bab-02/Bab_2_Workflow_ML.ipynb)

## Deskripsi
Folder ini berisi praktikum Bab 2 Mata Kuliah Machine Learning mengenai alur kerja sistematis berbasis metodologi **CRISP-DM** serta diagnosis performa model lewat konsep **bias-variance**. Fokusnya bukan sekadar melatih model, tetapi membaca apakah performa terhambat *underfitting* atau *overfitting* menggunakan dataset sintetis (`make_classification`) dan model **Decision Tree** sebagai pembanding kompleksitas.

## Ringkasan Alur & Materi
* **Data & Pembagian:** mengimpor `pandas`, `numpy`, `matplotlib`, dan `scikit-learn`, membuat dataset sintetis ke DataFrame, lalu melakukan *stratified split* (`stratify=y`) agar proporsi kelas tetap seimbang.
* **Pelatihan & Kurva:** melatih Decision Tree dan menyusun `learning_curve` untuk memantau perubahan skor *training* serta validasi seiring bertambahnya data latih.
* **Interpretasi Hasil:** skor *training* dan validasi yang sama-sama rendah menandakan *underfitting* (bias tinggi), sedangkan *gap* besar dengan skor *training* jauh lebih tinggi menandakan *overfitting* (variance tinggi)—yang pada Decision Tree kompleks bisa ditekan dengan membatasi `max_depth` demi generalisasi.

## Tools & Capaian
* **Tools:** Python, Google Colab / Jupyter Notebook, Pandas, NumPy, Matplotlib, Scikit-learn.
* **Capaian:** memahami tahapan CRISP-DM, *stratified split*, membaca *learning curve*, dan menentukan langkah perbaikan bias-variance.
