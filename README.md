<p align="center">
  <img src="assets/logo.png" alt="Logo Analytic ways" width="150">
</p>

<h1 align="center">Analytic ways</h1>

<p align="center">
  <b>Dashboard analitik Machine Learning berbasis Streamlit</b><br>
  Unggah dataset · Latih model · Lihat Results
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Streamlit-1.x-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Status-Aktif-794D8F?style=flat-square" alt="Status">
</p>

---

## Pratinjau

<p align="center">
  <img src="assets/preview-home.png" alt="Pratinjau halaman Home Analytic ways" width="900">
</p>

<p align="center">
  <sub>Tampilan halaman Home — tema lavender, kartu alur kerja, fitur model, dan kartu tim pengembang berisi peran serta deskripsi.</sub>
</p>

---

## Daftar Isi

1. [Tentang](#tentang)
2. [Pratinjau](#pratinjau)
3. [Halaman](#halaman)
4. [Tim Pengembang](#tim-pengembang)
5. [Instalasi](#instalasi)
6. [Menjalankan Aplikasi](#menjalankan-aplikasi)
7. [Struktur Proyek](#struktur-proyek)
8. [Algoritma dan Pelatihan Model](#algoritma-dan-pelatihan-model)
9. [Catatan Penting](#catatan-penting)
10. [Palet Warna](#palet-warna)

---

## Tentang

**Analytic ways** adalah dashboard analitik machine learning tanpa kode (*no-code*).
Cukup unggah dataset CSV, pilih modul analisis, lalu dashboard akan **melatih model
langsung di dalam aplikasi** — tanpa menulis kode dan tanpa file model terpisah.

Alur singkat:

```text
Upload Data  ->  Supervised / Unsupervised Learning  ->  Results & unduh CSV
```

Fitur utama:

- **5 halaman**: Home, Upload Data, Supervised Learning, Unsupervised Learning, Results.
- Unggah dataset CSV dengan validasi otomatis (**maks 5 MB, 5.000 baris, 30 kolom**).
- Statistik ringkas dataset: jumlah baris/kolom, nilai kosong, numerik, pratinjau data,
  dan penjelajah distribusi kolom.
- Supervised Learning: pilihan tugas **Klasifikasi** atau **Regresi** dengan algoritma
  **XGBoost**, **Random Forest**, dan **SVM**, pengaturan target/fitur/parameter, proporsi
  data latih-uji, metrik evaluasi, dan visualisasi hasil.
- Unsupervised Learning: algoritma **ST-DBSCAN** (spasio-temporal) dan **SKATER**
  (klastering spasial berbasis graf), pemilihan fitur/atribut, parameter, keanggotaan
  klaster, metrik evaluasi, dan visualisasi hasil.
- Pembagian data latih/uji otomatis + evaluasi: Akurasi/Presisi/Recall/F1 untuk
  klasifikasi, R²/MAE/RMSE untuk regresi, serta Silhouette/Davies-Bouldin untuk klastering.
- Results: menampilkan hasil supervised dan unsupervised, tabel, visualisasi, serta
  unduh hasil prediksi atau klaster dalam format CSV.

---

## Halaman

| Halaman | Fungsi |
| --- | --- |
| **Home** | Nama & deskripsi singkat aplikasi, panduan langkah, fitur model, kartu tim pengembang dengan peran & deskripsi, navigasi ke modul analisis |
| **Upload Data** | Unggah dataset CSV, validasi batas file, kartu statistik dasar (observasi, variabel, missing values), pratinjau data, penjelajah kolom |
| **Supervised Learning** | Pilih tipe tugas (Klasifikasi/Regresi) & algoritma, pilih target & fitur, atur parameter dan proporsi data latih/uji, latih model, tampilkan prediksi, metrik, dan visualisasi |
| **Unsupervised Learning** | Pilih algoritma (ST-DBSCAN/SKATER), pilih fitur/atribut & parameter, latih model, tampilkan keanggotaan klaster, metrik evaluasi, dan visualisasi |
| **Results** | Menampilkan hasil analisis terbaru supervised dan unsupervised, tabel, visualisasi, serta unduhan CSV prediksi/klaster |

---

## Tim Pengembang

| Nama | NIM | Peran | Deskripsi |
| --- | --- | --- | --- |
| Farrel Pandyatama Ismail | 24031030037 | The Leader | Mengawal arah proyek, menyelaraskan ekspektasi pemangku kepentingan (stakeholder), dan memastikan dashboard selaras dengan visi bisnis. |
| Amalia Tetra Sahara | 24031030034 | The Strategist | Menerjemahkan masalah bisnis menjadi metrik utama (KPI) dan memastikan setiap visualisasi mendorong keputusan yang berdampak. |
| Ridho Adhirangga Satryatama | 24031030011 | The Designer | Merancang antarmuka (UI/UX), hierarki visual, dan alur interaksi agar dashboard intuitif, estetis, dan mudah dipahami. |
| Alfina Rahmayanti | 24031030017 | The Architect | Membangun fondasi teknis, data modeling, dan optimasi query agar pemrosesan data cepat, akurat, dan stabil. |
| Syamaidzar Alisandaru Ar Rozin | 24031030051 | The Survivor | Menangani masalah mendesak, data kotor, perubahan kebutuhan mendadak (ad-hoc), dan keterbatasan sumber daya agar dashboard tetap rilis tepat waktu. |

---

## Instalasi

Prasyarat: **Python 3.10+** dan `pip`.

```bash
# 1. Masuk ke folder proyek
cd ml-studio-streamlit

# 2. (Disarankan) buat virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 3. Pasang dependensi
pip install -r requirements.txt
```

---

## Menjalankan Aplikasi

```bash
streamlit run app.py
```

Aplikasi terbuka otomatis di browser pada **http://localhost:8501**.

---

## Struktur Proyek

```text
ml-studio-streamlit/
├── app.py                       # Aplikasi utama (halaman, pelatihan model, analisis)
├── models/
│   ├── __init__.py
│   ├── stdbscan_module.py       # Logika ST-DBSCAN (spatio-temporal clustering)
│   └── skater_module.py         # Logika SKATER (spatial clustering)
├── assets/
│   ├── logo.png                 # Logo Analytic ways (brand, hero, favicon)
│   └── preview-home.png         # Pratinjau halaman Home untuk README
├── requirements.txt             # Dependensi Python
├── README.md                    # Dokumentasi
└── .streamlit/
    └── config.toml              # Tema lavender (warna UI Streamlit)
```

Dependensi utama pada `requirements.txt`: `streamlit`, `pandas`, `numpy`,
`scikit-learn`, `plotly`, `xgboost`, dan `scipy`.

---

## Algoritma dan Pelatihan Model

Semua model dilatih di dalam dashboard dari dataset yang diunggah. Pengguna membuka
**Supervised Learning** untuk klasifikasi/regresi atau **Unsupervised Learning** untuk
klastering.

| Tipe Tugas | Algoritma | Dukungan Integrasi | Parameter yang bisa diatur |
| --- | --- | --- | --- |
| **Klasifikasi** | XGBoost (`XGBClassifier`) | Project-Akhir-tim-D | `n_estimators`, `max_depth`, `learning_rate` |
| **Klasifikasi** | Random Forest (`RandomForestClassifier`) | Project-Akhir-tim-D | `n_estimators`, `max_depth` |
| **Klasifikasi** | SVM (`SVC`) | Bawaan dashboard | Nilai C, kernel (`rbf` / `linear` / `poly`) |
| **Regresi** | XGBoost (`XGBRegressor`) | Project-Akhir-tim-D | `n_estimators`, `max_depth`, `learning_rate` |
| **Regresi** | Random Forest (`RandomForestRegressor`) | Project-Akhir-tim-D | `n_estimators`, `max_depth` |
| **Regresi** | SVM (`SVR`) | Bawaan dashboard | Nilai C, epsilon |
| **Klastering** | ST-DBSCAN | Project-Akhir-tim-D | Kolom koordinat & waktu, `eps1` (spasial), `eps2` (jam), `min_pts` |
| **Klastering** | SKATER | Project-Akhir-tim-D | Kolom koordinat & atribut, jumlah klaster `k`, tetangga KNN, ukuran minimum klaster, mode geografis (haversine), kriteria pemotongan (SSD / jarak centroid), sumber graf KNN atau kolom tetangga |

### Cara melatih model

1. Buka halaman **Upload Data**, lalu unggah dataset CSV dan periksa statistik,
   pratinjau, serta penjelajah kolom.
2. Buka **Supervised Learning** untuk klasifikasi/regresi:
   - Pilih **Tipe Tugas Model**: **Klasifikasi** atau **Regresi**, lalu pilih
     **Algoritma** (XGBoost, Random Forest, atau SVM).
   - Pilih **Variabel Target** (untuk regresi dibatasi ke kolom numerik) dan
     **Variabel Fitur** (kolom numerik dataset).
   - Atur **Parameter model** dan **Proporsi data uji** (default 20%).
   - Klik **Latih & Analisis Model**. Hasil prediksi, metrik, dan visualisasi langsung
     tampil di halaman tersebut dan tersimpan di halaman **Results**.
3. Buka **Unsupervised Learning** untuk klastering:
   - Pilih **Algoritma Clustering**: **ST-DBSCAN** atau **SKATER**.
   - **ST-DBSCAN**: pilih kolom koordinat Y (latitude), koordinat X (longitude), dan
     variabel waktu (temporal). Nilai awal `eps1` dan `eps2` disarankan otomatis dari
     sebaran data dan bisa diubah, bersama `min_pts`.
   - **SKATER**: pilih kolom koordinat Y/X dan atribut numerik yang dikelompokkan,
     lalu atur jumlah klaster `k`, jumlah tetangga KNN, ukuran minimum klaster, mode
     koordinat geografis, kriteria pemotongan edge, dan sumber hubungan ketetanggaan
     (otomatis dari koordinat atau dari kolom daftar tetangga di CSV).
   - Klik **Latih & Analisis Model**. Keanggotaan klaster, metrik, dan visualisasi
     langsung tampil di halaman tersebut dan tersimpan di halaman **Results**.
4. Buka **Results** untuk melihat hasil supervised dan unsupervised, serta mengunduh
   hasil prediksi/klaster dalam format CSV.

### Cara dashboard mengevaluasi

- **Klasifikasi/Regresi:** data dibagi menjadi data latih dan data uji (default
  80% / 20%, stratifikasi untuk klasifikasi). Preprocessing (`SimpleImputer` median,
  ditambah `StandardScaler` untuk SVM) dibungkus dalam pipeline dan hanya dilatih dari
  data latih, sehingga evaluasi tidak bocor. XGBoost dan Random Forest tidak memerlukan
  penskalaan fitur.
- **Klasifikasi** dievaluasi dengan Akurasi, Presisi (macro), Recall (macro), dan
  F1-Score (macro), serta confusion matrix. Target teks/string ditangani otomatis
  (XGBoost menggunakan `LabelEncoder`).
- **Regresi** dievaluasi dengan R², MAE, RMSE, dan rata-rata aktual.
- **Tabel hasil supervised** menampilkan prediksi untuk **seluruh baris dataset**,
  sedangkan metrik dihitung pada **data uji**.
- **ST-DBSCAN** menampilkan jumlah klaster, jumlah/persentase titik noise, Silhouette
  Score dan Davies-Bouldin (dihitung tanpa noise bila minimal ada 2 klaster non-noise),
  peta sebaran spasial, distribusi temporal, dan tabel hasil berlabel klaster.
- **SKATER** menampilkan jumlah klaster, Silhouette Score, Davies-Bouldin Index,
  Calinski-Harabasz, peta sebaran klaster (opsional dengan garis MST), grafik pemilihan
  jumlah klaster `k`, tabel profil rata-rata atribut tiap klaster, dan unduhan CSV hasil.

---

## Catatan Penting

- **Variabel fitur harus numerik**; dashboard mengonversinya ke `float` sebelum
  melatih model supervised.
- Nilai kosong pada fitur diisi otomatis dengan **median** kolom; baris dengan
  target kosong dilewati saat pelatihan supervised.
- Dataset minimal **10 baris** untuk supervised. Untuk klasifikasi, setiap kelas
  sebaiknya punya cukup anggota agar stratifikasi dan evaluasi berjalan baik.
- **ST-DBSCAN** membutuhkan minimal 2 kolom numerik (koordinat) dan 1 kolom waktu
  yang dapat diparse sebagai tanggal/waktu, serta minimal 5 baris valid setelah
  pembersihan nilai kosong/tanggal.
- **SKATER** membutuhkan minimal 3 kolom numerik (2 koordinat + minimal 1 atribut),
  minimal 10 baris valid setelah menghapus missing value, dan koordinat derajat
  (rentang latitude −90..90, longitude −180..180) bila mode haversine aktif.
- Setiap pelatihan supervised baru akan menggantikan hasil supervised sebelumnya, dan
  pelatihan unsupervised baru akan menggantikan hasil unsupervised sebelumnya; keduanya
  ditampilkan di halaman **Results**. Mengunggah dataset baru akan mereset seluruh hasil
  analisis.

---

## Palet Warna & Gaya Desain

Dashboard memakai gaya **Neumorphism / Soft UI**: permukaan lavender lembut dengan
shadow timbul (raised) dan cekung (inset), sudut membulat besar, tanpa gradasi berat
atau dekorasi berlebihan.

| Peran | Warna / Nilai |
| --- | --- |
| Primary accent | `#794D8F` |
| Accent dark | `#6B3F84` |
| Mid purple (grafik) | `#9B6DB0` |
| Soft purple (grafik) | `#BA8FCC` |
| Surface / Background | `#ECEBF5` |
| Surface dropdown | `#F2F1FA` |
| Shadow gelap | `rgba(200,195,220,.95)` |
| Shadow terang | `#FFFFFF` |
| Text utama | `#3D2549` |
| Text sekunder | `#6A5C7B` |
