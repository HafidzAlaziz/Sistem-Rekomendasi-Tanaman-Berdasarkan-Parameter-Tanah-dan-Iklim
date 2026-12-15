# Sistem Rekomendasi Tanaman (*Crop Recommendation*) Berdasarkan Parameter Tanah dan Iklim

**Proyek Tugas Besar UTS — Mata Kuliah Machine Learning**

- **Judul:** Sistem Rekomendasi Tanaman (*Crop Recommendation*) Berdasarkan Parameter Tanah dan Iklim Menggunakan Perbandingan Algoritma *Decision Tree*, *Random Forest*, dan *k-Nearest Neighbors*
- **Dataset:** Crop Recommendation (`data/Crop_recommendation.csv`, 2.200 sampel, 7 fitur numerik, 22 kelas tanaman)
- **Anggota Kelompok:**
  - Muhammad Hafidz Alaziz (`251552010034`)
  - Abdurrahman As Sudais (`251552010004`)
- **Program Studi:** Teknik Informatika — STMIK Tazkia (2026)

## Struktur Repositori

```text
.
├── data/
│   ├── Crop_recommendation.csv       # Dataset utama (2.200 baris, 8 kolom)
│   └── README.md                     # Dokumentasi dataset & deskripsi fitur
├── notebooks/
│   ├── 01_eda.ipynb                  # Exploratory Data Analysis (EDA) & visualisasi data
│   ├── 02_model.ipynb                # Pelatihan & evaluasi 3 model (DT, RF, kNN)
│   └── 03_analisis.ipynb             # Analisis kesalahan, confusion matrix & feature importance
├── hasil/
│   ├── metrics_summary.csv           # Tabel ringkasan metrik evaluasi model
│   ├── metrics_summary.json          # Detail statistik EDA & evaluasi model
│   └── figures/                      # Grafik EDA, perbandingan model, CM, & feature importance
├── laporan/
│   └── laporan.pdf                   # Laporan UTS (8–12 halaman)
├── slide/
│   └── presentasi_uts.pptx           # Slide presentasi UTS
├── src/
│   └── train_and_eda.py              # Skrip pipeline lengkap EDA + pelatihan & evaluasi
├── AI-USAGE.md                       # Catatan penggunaan AI selama pengerjaan tugas
├── requirements.txt                  # Daftar dependensi Python
└── README.md
```

## Ringkasan Hasil Model (UTS)

Evaluasi menggunakan pembagian data **80% Train / 20% Test** (*stratified*, `random_state=42`) dan **5-Fold Stratified Cross-Validation**:

| Model | 5-Fold CV Accuracy | Test Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **99.38% ± 0.61%** | **99.55%** | **0.9957** | **0.9955** | **0.9955** |
| Decision Tree | 98.52% ± 0.68% | 97.95% | 0.9806 | 0.9795 | 0.9794 |
| kNN (k=5, Scaled) | 96.53% ± 1.21% | 97.95% | 0.9804 | 0.9795 | 0.9793 |

## Cara Menjalankan

1. Pasang dependensi:
   ```bash
   pip install -r requirements.txt
   ```
2. Jalankan notebook secara berurutan (`Restart and Run All`):
   - `notebooks/01_eda.ipynb`
   - `notebooks/02_model.ipynb`
   - `notebooks/03_analisis.ipynb`
3. Atau jalankan skrip pipeline langsung:
   ```bash
   python src/train_and_eda.py
   ```
