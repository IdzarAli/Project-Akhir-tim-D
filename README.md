# Analytic ways — Dashboard Analytic (Streamlit)

Dashboard analitik machine learning berbasis web, dibangun dengan **Python + Streamlit**,
dengan tema lavender/ungu.

**Dashboard ini tidak melatih model.** Model machine learning dibuat dan dilatih di
**luar dashboard**, disimpan sebagai file (`.pkl` / `.joblib`), lalu **diunggah secara
manual** ke dashboard untuk dianalisis.

## Halaman

| Halaman | Fungsi |
| --- | --- |
| **Home** | Sambutan, panduan 3 langkah, alur kerja model, fitur model, tabel tim pengembang |
| **Input Data dan Model** | Unggah dataset CSV, kartu statistik, **unggah file model eksternal** |
| **Result Analytic** | Kartu metrik, visualisasi (PCA / confusion matrix / kepentingan fitur), tabel hasil, unduh CSV |

## Alur Kerja

1. **Siapkan model di luar dashboard** — latih model apa pun yang punya metode `predict()`
   (scikit-learn, XGBoost, LightGBM, dll.), lalu simpan:

   ```python
   import joblib
   joblib.dump(model, "model.pkl")     # atau model.save()
   ```

2. **Unggah ke dashboard** — buka halaman *Input Data dan Model*:
   unggah dataset CSV, unggah file model, pilih tipe tugas
   (Klasifikasi / Regresi / Klastering), kolom target (opsional, untuk evaluasi),
   dan kolom fitur sesuai urutan saat model dilatih, lalu klik **Muat & Validasi Model**.

3. **Lihat hasil** — halaman *Result Analytic* menampilkan:
   - *Klasterisasi*: Silhouette Score, Davies-Bouldin, scatter 2D PCA, distribusi klaster
   - *Klasifikasi/Regresi*: Akurasi/Presisi/Recall/F1 atau R²/MAE/RMSE (jika target dipilih),
     confusion matrix, kepentingan fitur
   - Tabel hasil + tombol **Unduh CSV Hasil** untuk semua tipe tugas

## Struktur Proyek

```
ml-studio-streamlit/
├── app.py                  # Aplikasi utama (semua halaman + analisis model eksternal)
├── assets/
│   └── logo.png            # Logo Analytic ways (brand, favicon, hero)
├── requirements.txt        # Dependensi Python
├── README.md               # Dokumentasi
└── .streamlit/
    └── config.toml         # Tema lavender (warna UI Streamlit)
```

## Cara Menjalankan

```bash
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi terbuka di browser pada `http://localhost:8501`.

## Palet Warna

Diambil dari palet lavender "Сирень" (7 warna):

`#794D8F` · `#9B6DB0` · `#BA8FCC` · `#D8B3E6` · `#E9CEF2` · `#F5E3FA` · `#FDF5FF`
