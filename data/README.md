# Dataset: Crop Recommendation

## Deskripsi Umum
Dataset ini berisi data parameter nutrisi tanah dan kondisi iklim untuk merekomendasikan jenis tanaman pertanian yang paling sesuai (**22 kelas tanaman**).

- **File:** `Crop_recommendation.csv`
- **Jumlah Sampel:** 2.200 baris
- **Jumlah Kolom:** 8 kolom (7 fitur numerik + 1 kolom target `label`)
- **Missing Values:** 0
- **Duplikat:** 0
- **Distribusi Kelas:** Seimbang (*balanced*), masing-masing **100 sampel per kelas** untuk 22 jenis tanaman (`apple`, `banana`, `blackgram`, `chickpea`, `coconut`, `coffee`, `cotton`, `grapes`, `jute`, `kidneybeans`, `lentil`, `maize`, `mango`, `mothbeans`, `mungbean`, `muskmelon`, `orange`, `papaya`, `pigeonpeas`, `pomegranate`, `rice`, `watermelon`).

## Deskripsi Kolom

| Kolom | Tipe | Deskripsi | Satuan |
| :--- | :--- | :--- | :--- |
| `N` | Numerik (`int`) | Rasio kandungan Nitrogen dalam tanah | ppm / rasio |
| `P` | Numerik (`int`) | Rasio kandungan Fosfor dalam tanah | ppm / rasio |
| `K` | Numerik (`int`) | Rasio kandungan Kalium dalam tanah | ppm / rasio |
| `temperature` | Numerik (`float`) | Suhu lingkungan | °C |
| `humidity` | Numerik (`float`) | Kelembaban udara relatif | % |
| `ph` | Numerik (`float`) | Tingkat keasaman tanah (pH) | skala 0–14 |
| `rainfall` | Numerik (`float`) | Curah hujan | mm |
| `label` | Kategorikal (`str`) | Jenis tanaman yang direkomendasikan (target) | 22 kelas |

## Sumber Dataset
Crop Recommendation Dataset (Atharva Ingle / Kaggle, *Precision Agriculture*):
`https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset`
