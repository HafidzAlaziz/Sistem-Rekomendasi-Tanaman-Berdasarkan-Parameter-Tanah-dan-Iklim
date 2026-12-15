# AI Usage Disclosure (`AI-USAGE.md`)

Dokumen ini mencatat penggunaan alat bantu kecerdasan buatan (*Artificial Intelligence*) selama pengerjaan Tugas Besar UTS Mata Kuliah *Machine Learning* kelompok kami.

## Informasi Proyek
- **Judul:** Sistem Rekomendasi Tanaman (*Crop Recommendation*) Berdasarkan Parameter Tanah dan Iklim Menggunakan Perbandingan Algoritma Decision Tree, Random Forest, dan k-Nearest Neighbors
- **Anggota Kelompok:**
  - Muhammad Hafidz Alaziz (251552010034)
  - Abdurrahman As Sudais (251552010004)

## Alat Bantu AI yang Digunakan
1. **Asisten AI Coding & Dokumentasi (Antigravity / LLM Assistant)**
   - **Tujuan penggunaan:**
     - Membantu menyusun struktur proyek, kode *pipeline* EDA, pelatihan, dan evaluasi model pada `src/train_and_eda.py` serta pemisahan *notebook* (`01_eda.ipynb`, `02_model.ipynb`, `03_analisis.ipynb`).
     - Membantu merapikan penyusunan laporan UTS (`laporan/laporan.pdf`), *slide* presentasi, dan dokumentasi repositori (`README.md`, `data/README.md`, `AI-USAGE.md`).
   - **Verifikasi manusia:**
     - Seluruh kode *notebook* dijalankan ulang secara penuh (*Restart and Run All*) untuk memverifikasi tidak ada galat dan seluruh metrik, tabel, serta grafik dihasilkan langsung dari dataset `data/Crop_recommendation.csv`.
     - Seluruh angka hasil evaluasi pada laporan dan *slide* dicocokkan langsung dengan keluaran aktual di `hasil/metrics_summary.csv` dan `hasil/metrics_summary.json`.

## Prinsip Penggunaan
- AI digunakan sebagai alat bantu produktivitas dan penulisan kode/dokumentasi, bukan pengganti pemahaman konsep *Machine Learning*.
- Semua keputusan metodologi (*train/test split* 80/20 *stratified*, *5-fold stratified cross-validation*, pemilihan fitur, dan interpretasi kesalahan klasifikasi) ditinjau dan diverifikasi oleh anggota kelompok.
