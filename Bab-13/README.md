# Bab 13: Convulational Neural Network (CNN) dan Transfer Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/revdumpp/praktikum-ML/blob/main/Bab-13/Bab_13_CNN.ipynb)

## Deskripsi
Praktikum ini membahas **Convolutional Neural Network (CNN)** dan **Transfer Learning** (mulai sub-bab 13.10–13.11) menggunakan **MobileNetV2** (*feature extraction*) untuk klasifikasi citra dengan dataset terbatas, dilengkapi perhitungan ukuran *feature map* (32×32 dengan filter 5×5, *padding*=2 → 32×32 di *stride*=1 dan 16×16 di *stride*=2).

## Materi yang Dipelajari
* **Data & Preprocessing:** memuat dataset folder per kelas via `image_dataset_from_directory` (160×160, *batch size* 32) dan normalisasi memakai `preprocess_input` MobileNetV2.
* **Arsitektur & Pelatihan:** `MobileNetV2(include_top=False, weights="imagenet")` dengan `trainable=False`, ditambah `GlobalAveragePooling2D`, `Dense(128, relu)`, `Dropout(0.3)`, dan `Dense(n_kelas, softmax)`, dilatih 5 epoch (Adam, `sparse_categorical_crossentropy`).
* **Evaluasi & Kurva:** `model.evaluate` pada data validasi serta grafik perbandingan *training accuracy* vs *validation accuracy*.

## Alur Praktikum
`13.1` Persiapan Library → `13.2` Import Dataset Citra → `13.3` Preprocessing (`preprocess_input`) → `13.4` Training MobileNetV2 → `13.5` Evaluasi → `13.6` Kurva Akurasi → `13.11.1` Interpretasi.

## Interpretasi Hasil
Pembekuan bobot *base model* membuat pelatihan jauh lebih cepat karena hanya *head* klasifikasi yang diperbarui. Jika akurasi validasi masih kurang, lakukan *fine-tuning* dengan membuka beberapa *layer* akhir memakai *learning rate* kecil (misalnya `1e-5`) agar bobot pre-trained tidak rusak.

## Tools
Python, Google Colab / Jupyter Notebook, TensorFlow / Keras, MobileNetV2 (ImageNet), Matplotlib.

## Tujuan Pembelajaran
* Memahami operasi konvolusi, *padding*, *stride*, *pooling*, serta perhitungan ukuran *feature map*.
* Membangun *transfer learning* berbasis MobileNetV2 dan membaca kurva akurasi validasi.
* Menentukan kapan melakukan *fine-tuning* dengan *learning rate* rendah.
