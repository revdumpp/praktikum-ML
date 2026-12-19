# Bab 11: Dimensionality Reduction: PCA, T-SNA, dan LDA

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/revdumpp/praktikum-ML/blob/main/Bab-11/Bab_11_Dimensionality.ipynb)

## Deskripsi
Praktikum ini membahas **Reduksi Dimensi** (mulai sub-bab 11.11) pada dataset **Digits** (1.797 data, 64 fitur) menggunakan **PCA**, **t-SNE**, dan **LDA**, lengkap dengan studi kasus bioinformatika (11.9) serta perhitungan *eigenvalue* matriks kovarians (11.10, $\lambda_1 = 2{,}443$ atau 81,4% varians). Fokusnya adalah menekan *curse of dimensionality* tanpa membuang informasi inti.

## Materi yang Dipelajari
* **Data & Scaling:** memuat `load_digits()` dan melakukan standardisasi dengan `StandardScaler` sebelum reduksi berbasis varians.
* **Teknik & Evaluasi:** menerapkan `PCA(n_components=0.90)`, `TSNE(n_components=2, perplexity=30)`, dan `LinearDiscriminantAnalysis(n_components=2)` (berbasis label), lalu memeriksa *explained variance ratio*.
* **Visualisasi:** *scatter plot* berdampingan untuk membandingkan pemisahan *cluster* PCA 2D dan t-SNE 2D berdasarkan label angka.

## Alur Praktikum
`11.1` Persiapan Library → `11.2` Import Dataset Digits → `11.3` StandardScaler → `11.4` Training PCA, t-SNE & LDA → `11.5` Explained Variance Ratio → `11.6` Visualisasi PCA vs t-SNE → `11.11.1` Interpretasi.

## Interpretasi Hasil
`PCA(n_components=0.90)` otomatis memilih jumlah komponen minimum untuk mempertahankan 90% varians. Secara visual, t-SNE umumnya memisahkan *cluster* lebih tegas, sedangkan PCA lebih praktis dipakai sebagai *preprocessing* data baru sebelum klasifikasi.

## Tools
Python, Google Colab / Jupyter Notebook, NumPy, Matplotlib, Scikit-learn.

## Tujuan Pembelajaran
* Memahami *curse of dimensionality*, *eigenvalue*, *explained variance ratio*, dan pentingnya *scaling*.
* Menerapkan PCA, t-SNE, serta LDA untuk reduksi dimensi dan visualisasi 2D.
* Memilih metode reduksi dimensi yang tepat antara kebutuhan visualisasi dan *preprocessing* model.
