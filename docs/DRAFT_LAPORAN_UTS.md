# DRAFT LAPORAN UTS MACHINE LEARNING
## Sistem Rekomendasi Tanaman (Crop Recommendation) Menggunakan Perbandingan Algoritma Decision Tree, Random Forest, dan k-Nearest Neighbors

> **Catatan untuk Rekan Kelompok (Yang Melanjutkan Laporan):**
> - Seluruh angka statistik dataset, hasil pengujian model, dan grafik di folder `../outputs/figures/` sudah **hasil running asli** dari `src/train_and_eda.py`.
> - Bagian bertanda **`[LANJUTIN TEMAN]`** adalah bagian yang perlu diperluas narasinya, ditambahkan sitasi lengkap, atau disesuaikan dengan format template Word/PDF kampus.

---

### Halaman Judul `[LANJUTIN TEMAN]`
- Nama Mata Kuliah: Machine Learning
- Judul Proyek: Sistem Rekomendasi Tanaman Berdasarkan Parameter Tanah dan Iklim Menggunakan Decision Tree, Random Forest, dan k-Nearest Neighbors
- Nama & NIM Anggota Kelompok: `[Isi Nama & NIM]`
- Program Studi / Fakultas / Universitas: `[Isi Prodi & Kampus]`
- Tahun: 2026

---

## BAB 1: PENDAHULUAN

### 1.1 Latar Belakang
Pemilihan jenis tanaman yang tepat sesuai dengan kondisi tanah dan iklim merupakan faktor krusial dalam meningkatkan produktivitas pertanian (*precision agriculture*). Kesalahan dalam menentukan komoditas tanam dapat mengakibatkan penurunan hasil panen, pemborosan pupuk, serta kerugian ekonomi bagi petani.

Dengan memanfaatkan teknik *Machine Learning*, rekomendasi tanaman dapat dilakukan secara objektif berdasarkan data historis parameter nutrisi tanah—yaitu Nitrogen (`N`), Fosfor (`P`), Kalium (`K`), tingkat keasaman tanah (`ph`)—serta parameter iklim seperti suhu (`temperature`), kelembaban (`humidity`), dan curah hujan (`rainfall`).

Pada proyek UTS ini, dilakukan eksplorasi data serta perbandingan performa tiga algoritma klasifikasi klasik, yaitu **Decision Tree**, **Random Forest**, dan **k-Nearest Neighbors (kNN)**, untuk menentukan model terbaik sebagai *baseline* sebelum dikembangkan lebih lanjut menggunakan pendekatan *Deep Learning* pada tahap UAS.

`[LANJUTIN TEMAN: Tambahkan 1-2 paragraf konteks pertanian/urgensi precision agriculture + kutip 1-2 referensi dari Jurnal Pepadun / Nature Scientific Reports.]`

### 1.2 Rumusan Masalah
1. Bagaimana karakteristik dan distribusi parameter tanah serta iklim pada dataset *Crop Recommendation*?
2. Bagaimana perbandingan performa algoritma Decision Tree, Random Forest, dan k-Nearest Neighbors (kNN) dalam mengklasifikasikan 22 jenis tanaman?
3. Fitur apa yang paling berpengaruh dalam menentukan rekomendasi tanaman pada model terbaik?

### 1.3 Tujuan Penelitian
1. Melakukan *Exploratory Data Analysis* (EDA) pada dataset *Crop Recommendation*.
2. Mengimplementasikan dan mengevaluasi model Decision Tree, Random Forest, dan kNN menggunakan metrik Accuracy, Precision, Recall, F1-Score, dan 5-Fold Cross-Validation.
3. Mengidentifikasi model *baseline* terbaik beserta fitur paling dominan untuk pengembangan lanjutan pada tahap UAS.

### 1.4 Batasan Masalah
- Dataset yang digunakan adalah `Crop_recommendation.csv` berjumlah 2.200 sampel dengan 7 fitur numerik dan 22 kelas tanaman.
- Evaluasi pada tahap UTS difokuskan pada tiga model klasik (*Decision Tree*, *Random Forest*, dan *kNN*).

---

## BAB 2: TINJAUAN PUSTAKA

### 2.1 Penelitian Terkait (*Related Work*)
1. **Model Comparison and Feature Selection for Crop Recommendation (Jurnal Pepadun, FMIPA Unila):** `[LANJUTIN TEMAN: Ringkas metode, dataset, dan hasil utama dari artikel https://pepadun.fmipa.unila.ac.id/index.php/jurnal/article/view/345 serta lengkapi nama penulis & tahunnya.]`
2. **Nature Scientific Reports (`s41598-026-79367-4`):** `[LANJUTIN TEMAN: Buka PDF/artikel https://www.nature.com/articles/s41598-026-79367-4, ringkas metode dan temuannya, lalu lengkapi sitasi.]`

### 2.2 Landasan Teori
#### 2.2.1 Decision Tree
Decision Tree adalah algoritma *supervised learning* berbasis struktur pohon yang mempartisi ruang fitur secara rekursif menggunakan kriteria pemisahan seperti Gini Impurity atau Entropy. Model ini mudah diinterpretasikan, namun rentan mengalami *overfitting* pada data latih.

#### 2.2.2 Random Forest
Random Forest merupakan metode *ensemble learning* berbasis *bagging* yang menggabungkan banyak pohon keputusan (*decision trees*) yang dilatih pada subset data dan subset fitur secara acak (Breiman, 2001). Prediksi akhir ditentukan melalui *majority voting*, sehingga mampu mengurangi variansi dan meningkatkan akurasi generalisasi.

#### 2.2.3 k-Nearest Neighbors (kNN)
kNN adalah algoritma klasifikasi berbasis jarak (*instance-based learning*) yang menentukan kelas suatu data uji berdasarkan mayoritas kelas dari `k` tetangga terdekatnya (misalnya menggunakan jarak Euclidean). Karena bergantung pada jarak antar fitur, kNN memerlukan proses *feature scaling* (seperti `StandardScaler`) agar fitur berskala besar tidak mendominasi perhitungan jarak.

`[LANJUTIN TEMAN: Bisa tambahkan rumus singkat Gini/Euclidean atau penjelasan metrik evaluasi (Accuracy, Precision, Recall, F1-Score) sesuai gaya penulisan dosen.]`

---

## BAB 3: METODOLOGI PENELITIAN

### 3.1 Alur Penelitian
Tahapan penelitian terdiri dari:
1. **Pengumpulan Data:** Menggunakan dataset `Crop_recommendation.csv` (2.200 baris, 8 kolom).
2. **Exploratory Data Analysis (EDA):** Pengecekan *missing values*, duplikasi data, distribusi kelas, statistik deskriptif, dan matriks korelasi.
3. **Pra-pemrosesan Data:** Pembagian data latih dan uji sebesar **80% : 20%** (*stratified split*, `random_state=42`, sehingga 1.760 data latih dan 440 data uji). Khusus model kNN diterapkan `StandardScaler` di dalam `Pipeline` agar tidak terjadi *data leakage*.
4. **Pemodelan & Validasi:** Melatih **Decision Tree**, **Random Forest** (`n_estimators=100`), dan **kNN** (`n_neighbors=5`), serta melakukan validasi silang **5-Fold Stratified Cross-Validation** pada data latih.
5. **Evaluasi:** Membandingkan *CV Accuracy*, *Test Accuracy*, *Precision (Macro)*, *Recall (Macro)*, *F1-Score (Macro)*, *Confusion Matrix*, dan *Feature Importance*.

### 3.2 Deskripsi Dataset
Dataset memiliki 7 fitur prediktor numerik dan 1 kolom target (`label`) yang mencakup 22 jenis tanaman (*rice, maize, chickpea, kidneybeans, pigeonpeas, mothbeans, mungbean, blackgram, lentil, pomegranate, banana, mango, grapes, watermelon, muskmelon, apple, orange, papaya, coconut, cotton, jute, coffee*).

Tabel 3.1 Statistik Deskriptif Fitur Dataset (`n = 2.200`, Missing Values = 0, Duplikasi = 0):

| Fitur | Mean | Std | Min | Median (50%) | Max |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `N` (Nitrogen) | 50.55 | 36.92 | 0.00 | 37.00 | 140.00 |
| `P` (Fosfor) | 53.36 | 32.99 | 5.00 | 51.00 | 145.00 |
| `K` (Kalium) | 48.15 | 50.65 | 5.00 | 32.00 | 205.00 |
| `temperature` (°C) | 25.62 | 5.06 | 8.83 | 25.60 | 43.68 |
| `humidity` (%) | 71.48 | 22.26 | 14.26 | 80.47 | 99.98 |
| `ph` | 6.47 | 0.77 | 3.50 | 6.43 | 9.94 |
| `rainfall` (mm) | 103.46 | 54.96 | 20.21 | 94.87 | 298.56 |

---

## BAB 4: HASIL DAN PEMBAHASAN

### 4.1 Hasil Exploratory Data Analysis (EDA)
Berdasarkan hasil pemeriksaan awal:
- Jumlah sampel total adalah **2.200 baris** dengan **22 kelas tanaman**, di mana setiap kelas memiliki jumlah sampel seimbang yaitu **100 sampel per kelas** (*balanced dataset*).
- Tidak ditemukan *missing values* (0) maupun baris duplikat (0).

![Distribusi Kelas Tanaman](../outputs/figures/01_class_distribution.png)
*Gambar 4.1 Distribusi jumlah sampel untuk masing-masing 22 kelas tanaman.*

![Distribusi Fitur Numerik](../outputs/figures/02_feature_distributions.png)
*Gambar 4.2 Histogram distribusi nilai ketujuh fitur numerik.*

![Matriks Korelasi Antar Fitur](../outputs/figures/03_correlation_heatmap.png)
*Gambar 4.3 Matriks korelasi Pearson antar fitur.*

`[LANJUTIN TEMAN: Jelaskan singkat insight dari Gambar 4.2 dan Gambar 4.3, misalnya fitur mana yang punya rentang lebar atau korelasi tertinggi antara P dan K.]`

### 4.2 Hasil Evaluasi dan Perbandingan Model
Pengujian pada data uji (*test set*, `n = 440`) dan *5-Fold Stratified Cross-Validation* menghasilkan perbandingan performa berikut:

Tabel 4.1 Perbandingan Performa Model Klasifikasi:

| Model | 5-Fold CV Accuracy | Test Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **99.38% ± 0.61%** | **99.55%** | **0.9957** | **0.9955** | **0.9955** |
| Decision Tree | 98.52% ± 0.68% | 97.95% | 0.9806 | 0.9795 | 0.9794 |
| kNN (k=5, Scaled) | 96.53% ± 1.21% | 97.95% | 0.9804 | 0.9795 | 0.9793 |

![Perbandingan Performa Model](../outputs/figures/04_model_comparison.png)
*Gambar 4.4 Perbandingan Test Accuracy, 5-Fold CV Accuracy, dan F1-Score Macro ketiga model.*

### 4.3 Analisis Model Terbaik & Feature Importance
Model **Random Forest** memperoleh performa tertinggi dengan **Test Accuracy 99.55%** dan **5-Fold CV Accuracy 99.38% (± 0.61%)**, mengungguli Decision Tree (97.95%) dan kNN (97.95%). Hal ini menunjukkan bahwa mekanisme *ensemble* pada Random Forest efektif menekan variansi dibandingkan pohon tunggal (*Decision Tree*).

![Confusion Matrix Random Forest](../outputs/figures/05_confusion_matrix_best.png)
*Gambar 4.5 Confusion Matrix model terbaik (Random Forest) pada data uji.*

Berdasarkan perhitungan *feature importance* dari Random Forest:
1. `rainfall`: **0.2302**
2. `humidity`: **0.2242**
3. `K` (Kalium): **0.1754**
4. `P` (Fosfor): **0.1508**
5. `N` (Nitrogen): **0.0964**
6. `temperature`: **0.0724**
7. `ph`: **0.0506**

![Feature Importance Random Forest](../outputs/figures/06_feature_importance_rf.png)
*Gambar 4.6 Peringkat tingkat kepentingan fitur pada model Random Forest.*

Terlihat bahwa faktor iklim (**curah hujan / `rainfall`** dan **kelembaban / `humidity`**) serta unsur hara **Kalium (`K`)** dan **Fosfor (`P`)** menjadi fitur paling dominan dalam membedakan kebutuhan antar jenis tanaman.

`[LANJUTIN TEMAN: Tambahkan pembahasan kelas mana saja yang masih sedikit tertukar di Confusion Matrix (Gambar 4.5) jika ada.]`

---

## BAB 5: KESIMPULAN DAN SARAN

### 5.1 Kesimpulan
1. Dataset *Crop Recommendation* (2.200 sampel, 22 kelas) bersifat seimbang (100 sampel/kelas) serta bersih dari *missing values* dan duplikasi.
2. Dari tiga model yang diuji, **Random Forest** memberikan performa terbaik dengan **Test Accuracy 99.55%**, **F1-Score Macro 0.9955**, dan **5-Fold CV Accuracy 99.38% ± 0.61%**, diikuti oleh Decision Tree (97.95%) dan kNN dengan `StandardScaler` (97.95%).
3. Fitur yang paling berpengaruh menurut Random Forest adalah `rainfall` (0.2302), `humidity` (0.2242), `K` (0.1754), dan `P` (0.1508).

### 5.2 Saran (Rencana Tahap UAS)
1. Mengembangkan model berbasis *Deep Learning* (seperti **MLP** dan **DNN**) pada tahap UAS untuk dibandingkan dengan *baseline* Random Forest.
2. Menambahkan teknik *hyperparameter tuning* serta memperluas tinjauan pustaka untuk penyusunan paper berformat IEEE.

---

## DAFTAR PUSTAKA `[LANJUTIN TEMAN: Lengkapi sitasi #1 dan #2]`

1. `[Penulis, Tahun]`, "Model Comparison and Feature Selection for Crop Recommendation," *Jurnal Pepadun*, FMIPA Universitas Lampung. [Online]. Tersedia: https://pepadun.fmipa.unila.ac.id/index.php/jurnal/article/view/345
2. `[Penulis, Tahun]`, "`[Judul Artikel]`," *Scientific Reports*, Nature. [Online]. Tersedia: https://www.nature.com/articles/s41598-026-79367-4
3. L. Breiman, "Random forests," *Mach. Learn.*, vol. 45, no. 1, pp. 5-32, 2001.
