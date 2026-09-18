# Apple Variety Classification using MobileNetV2 🍎🍏

## 📌 Deskripsi Proyek
Proyek ini adalah model *Deep Learning* untuk mengklasifikasikan 8 jenis apel yang berbeda menggunakan gambar. Model ini dibangun menggunakan arsitektur **MobileNetV2** dengan pendekatan *Transfer Learning* dan *Fine-Tuning* menggunakan TensorFlow/Keras. Proyek ini dirancang untuk dijalankan di lingkungan Kaggle dengan skrip dinamis yang dapat menemukan letak direktori dataset secara otomatis.

## 🚀 Fitur Utama
* **Pencarian Direktori Otomatis:** Dilengkapi dengan skrip Python untuk menelusuri direktori `/kaggle/input` secara otomatis dan menemukan folder dataset yang benar (`New_Train`, `New_Val`, `New_Test`).
* **Augmentasi Data Canggih:** Menggunakan `ImageDataGenerator` untuk melakukan augmentasi gambar (rotasi, pergeseran lebar/tinggi, *shear*, *zoom*, pembalikan horizontal, dan penyesuaian kecerahan) untuk mencegah *overfitting*.
* **Transfer Learning & Custom Head:** Memanfaatkan bobot (weights) ImageNet dari arsitektur MobileNetV2. Menambahkan *Custom Classification Head* yang terdiri dari lapisan `GlobalAveragePooling2D`, `Dropout`, `Dense` (dengan L2 Regularization), dan `BatchNormalization`.
* **Strategi Fine-Tuning:** Model dilatih dalam dua tahap (secara logis): membekukan (freeze) model dasar pada awalnya, kemudian membuka (*unfreeze*) 30 layer terakhir dari MobileNetV2 (dengan tetap membekukan lapisan Batch Normalization) untuk meningkatkan akurasi spesifik pada dataset apel.
* **Optimasi & Callbacks:** Menggunakan *Label Smoothing* (0.1) pada fungsi *Loss*, serta menggunakan `ModelCheckpoint` untuk menyimpan bobot terbaik dan `ReduceLROnPlateau` untuk menurunkan *learning rate* secara dinamis jika performa model sedang stagnan (plateau).

## 📊 Dataset
Dataset terdiri dari gambar apel yang dibagi menjadi 3 set (Train, Validation, Test) dengan 8 kelas kategori:
1. Apple Braeburn
2. Apple Crimson Snow
3. Apple Golden
4. Apple Granny Smith
5. Apple Pink Lady
6. Apple Red
7. Apple Red Delicious
8. Apple Red Yellow

## 🛠️ Teknologi yang Digunakan
* **Bahasa Pemrograman:** Python 3
* **Deep Learning Framework:** TensorFlow / Keras
* **Manipulasi Data:** NumPy, Pandas
* **Visualisasi:** Matplotlib, Seaborn
* **Machine Learning Tools:** Scikit-learn (Metrics)

## 📈 Arsitektur Model
1. **Base Model:** `MobileNetV2` (Weights: ImageNet, Include_top: False, Input_shape: 224x224x3).
2. **Custom Top Layers:**
   * GlobalAveragePooling2D
   * Dropout (0.5)
   * Dense (128 units, L2 Regularization: 1e-4)
   * BatchNormalization
   * ReLU Activation
   * Dropout (0.3)
   * Dense (8 units, Softmax Activation)

## 🏆 Hasil Pelatihan (Training Results)
Model dilatih selama 100 epoch menggunakan ukuran *batch* 32. Berdasarkan riwayat pelatihan, model menunjukkan performa yang luar biasa:
* **Validation Accuracy:** Mencapai hingga **~98.9%**
* **Validation Loss:** Stabil di angka **~0.52**
Metrik evaluasi selama pelatihan dapat divisualisasikan menggunakan fungsi plot (*Accuracy* & *Loss*) yang sudah disediakan di dalam kode.

## 💻 Cara Penggunaan
1. Kloning repositori ini:
   ```bash
   git clone [https://github.com/username_anda/nama-repo-anda.git](https://github.com/username_anda/nama-repo-anda.git)
