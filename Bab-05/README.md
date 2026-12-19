# Bab 5: Decision Tree: Algoritma Cart/ID3, dan Teknik Pruning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/revdumpp/praktikum-ML/blob/main/Bab-05/Bab_5_Decision_Tree.ipynb)

## Deskripsi
Praktikum ini membahas **Decision Tree** dan teknik **pruning** untuk menekan *overfitting* (mulai sub-bab 5.11) pada dataset **Breast Cancer** (klasifikasi tumor ganas vs jinak). Eksperimen membandingkan tiga pendekatan—tanpa *pruning*, *pre-pruning*, dan *post-pruning* (*Cost Complexity Pruning*)—serta latihan eksplorasi parameter dan kurva `ccp_alpha`.

## Materi yang Dipelajari
* **Data & Pembagian:** memuat `load_breast_cancer(as_frame=True)` dan *stratified split* (`test_size=0.2`).
* **Strategi Pruning:** membandingkan pohon penuh (`random_state=42`), *pre-pruning* (`max_depth=4`, `min_samples_leaf=5`), dan *post-pruning* berbasis `cost_complexity_pruning_path`.
* **Evaluasi & Struktur:** membandingkan *gap* akurasi *train*–*test*, *classification report*, serta visualisasi aturan keputusan dengan `plot_tree`.

## Alur Praktikum
`5.1` Persiapan Library → `5.2` Import Dataset → `5.3` Split Data → `5.4` Training (Tanpa/Pre/Post Pruning) → `5.5` Evaluasi → `5.6` Visualisasi Pohon → `5.11.1` Interpretasi → `5.12` Latihan.

## Interpretasi Hasil
Pohon tanpa *pruning* cenderung menunjukkan *gap* *train*–*test* yang lebar (*overfitting*), sedangkan *pre-pruning* maupun *post-pruning* mempersempit *gap* tersebut meski akurasi *train* sedikit turun. Pemilihan `ccp_alpha` dan kedalaman terbaik sebaiknya mengacu pada *validation curve* atau *cross-validation*.

## Tools
Python, Google Colab / Jupyter Notebook, Pandas, NumPy, Matplotlib, Scikit-learn.

## Tujuan Pembelajaran
* Memahami pemilihan *split* berbasis *Information Gain* dan risiko *overfitting* pada Decision Tree.
* Melatih serta membandingkan model tanpa *pruning*, *pre-pruning*, dan *post-pruning* (`ccp_alpha`).
* Membaca struktur pohon lewat `plot_tree` dan mengevaluasi *gap* performa *train* vs *test*.
