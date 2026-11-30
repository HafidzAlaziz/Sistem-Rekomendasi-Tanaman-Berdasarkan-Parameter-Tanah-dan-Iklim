# Crop Recommendation System (UTS & UAS Machine Learning)

Proyek klasifikasi rekomendasi tanaman berbasis parameter tanah dan iklim (`N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall`) menggunakan dataset **Crop Recommendation** (2.200 sampel, 22 kelas tanaman).

## Struktur Folder

```text
.
├── Crop_recommendation.csv          # Dataset utama (2.200 baris, 8 kolom)
├── src/
│   └── train_and_eda.py             # Pipeline EDA + training & evaluasi 3 model UTS
├── notebooks/
│   └── 01_eda_and_models.ipynb      # Jupyter Notebook untuk EDA + Decision Tree, Random Forest, kNN
├── outputs/
│   ├── metrics_summary.csv          # Ringkasan metrik evaluasi model (CSV)
│   ├── metrics_summary.json         # Detail statistik EDA & evaluasi model (JSON)
│   └── figures/                     # Grafik PNG siap tempel ke laporan
│       ├── 01_class_distribution.png
│       ├── 02_feature_distributions.png
│       ├── 03_correlation_heatmap.png
│       ├── 04_model_comparison.png
│       ├── 05_confusion_matrix_best.png
│       └── 06_feature_importance_rf.png
├── docs/
│   ├── TIMELINE.md                  # Timeline pengerjaan UTS sampai UAS
│   └── DRAFT_LAPORAN_UTS.md         # Draft Laporan UTS (BAB 1-5) untuk dilanjutkan
└── README.md
```

## Ringkasan Hasil Model (UTS)

Evaluasi menggunakan pembagian data **80% Train / 20% Test** (*stratified*) dan **5-Fold Stratified Cross-Validation**:

| Model | 5-Fold CV Accuracy | Test Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **99.38% ± 0.61%** | **99.55%** | **0.9957** | **0.9955** | **0.9955** |
| Decision Tree | 98.52% ± 0.68% | 97.95% | 0.9806 | 0.9795 | 0.9794 |
| kNN (k=5, Scaled) | 96.53% ± 1.21% | 97.95% | 0.9804 | 0.9795 | 0.9793 |

## Cara Menjalankan

```bash
python src/train_and_eda.py
```

Atau buka `notebooks/01_eda_and_models.ipynb` menggunakan Jupyter / VS Code / Google Colab.
