# Bab 10: Clustering: K-Means, Hierarchical Clustering, dan DBSCAN

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/revdumpp/praktikum-ML/blob/main/Bab-10/Bab_10_Clustering.ipynb)

## Deskripsi
Praktikum ini membahas **Clustering** pada *unsupervised learning* (mulai sub-bab 10.11) untuk segmentasi 300 data pelanggan sintetis (frekuensi belanja & nilai transaksi) menggunakan **K-Means**, **Hierarchical (Agglomerative)**, dan **DBSCAN**. Termasuk ilustrasi konvergensi *centroid* K-Means serta kewajiban *scaling* fitur sebelum pengelompokan berbasis jarak.

## Materi yang Dipelajari
* **Data & Scaling:** pembuatan dataset pelanggan sintetis (3 kelompok) dan standardisasi fitur memakai `StandardScaler`.
* **Algoritma & Evaluasi:** membandingkan `KMeans(n_clusters=3, n_init=10)`, `AgglomerativeClustering(n_clusters=3, linkage="ward")`, dan `DBSCAN(eps=0.3, min_samples=5)` lewat **Silhouette Score** serta jumlah *noise point* (label `-1`).
* **Visualisasi:** *scatter plot* 3 subplot berdampingan (K-Means, Hierarchical, DBSCAN) beserta dukungan dendogram/`linkage` dari SciPy.

## Alur Praktikum
`10.1` Persiapan Library → `10.2` Dataset Pelanggan → `10.3` StandardScaler → `10.4` Training K-Means, Agglomerative & DBSCAN → `10.5` Evaluasi → `10.6` Visualisasi → `10.11.1` Interpretasi.

## Interpretasi Hasil
Silhouette Score yang lebih tinggi menandakan *cluster* yang lebih padat dan terpisah rapi, sedangkan jumlah *noise point* pada DBSCAN membantu mengidentifikasi pelanggan dengan pola menyimpang yang layak ditinjau terpisah dari segmen utama.

## Tools
Python, Google Colab / Jupyter Notebook, NumPy, Matplotlib, Scikit-learn, SciPy.

## Tujuan Pembelajaran
* Memahami konsep *clustering*, iterasi konvergensi K-Means, serta perbedaan K-Means, Hierarchical, dan DBSCAN.
* Menerapkan `StandardScaler` dan membandingkan hasil segmentasi lewat Silhouette Score serta *noise point*.
* Membaca perbandingan visual antar-algoritma untuk menentukan pendekatan yang paling sesuai.
