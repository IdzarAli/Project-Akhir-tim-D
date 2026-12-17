<p align="center">
  <img src="assets/logo.png" alt="Logo Analytic ways" width="150">
</p>

<h1 align="center">Analytic ways</h1>

<p align="center">
  <b>Dashboard analitik Machine Learning berbasis Streamlit</b><br>
  Unggah dataset · Latih model · Lihat hasil
</p>

<p align="center">
  <a href="https://analytic-ways.streamlit.app/"><img src="https://img.shields.io/badge/Demo-Streamlit%20Cloud-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Demo"></a>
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
  <sub>Tampilan halaman Home dengan tema ungu pastel, kartu alur kerja, fitur model, dan kartu tim pengembang.</sub>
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
10. [Palet Warna dan Gaya Desain](#palet-warna-dan-gaya-desain)

---

## Tentang

**Analytic ways** adalah dashboard analitik machine learning tanpa kode.
Pengguna cukup mengunggah dataset CSV, memilih modul analisis, lalu dashboard
**melatih model langsung di dalam aplikasi** tanpa menulis kode dan tanpa file
model terpisah.

Coba aplikasinya di **https://analytic-ways.streamlit.app/**.

Alur singkat:

```text
Upload Data  ->  Supervised / Unsupervised Learning  ->  Results dan unduh CSV
```

Fitur utama:

- **5 halaman**: Home, Upload Data, Supervised Learning, Unsupervised Learning, dan Results.
- Unggah dataset CSV dengan validasi otomatis: maksimal 5 MB, 5.000 baris, dan 30 kolom.
- Statistik ringkas dataset: jumlah baris dan kolom, nilai kosong, kolom numerik,
  pratinjau data, serta penjelajah distribusi kolom.
- Supervised Learning untuk tugas **Klasifikasi** atau **Regresi** dengan algoritma
  **XGBoost**, **Random Forest**, dan **SVM**, lengkap dengan pengaturan target, fitur,
  parameter, proporsi data latih dan uji, metrik evaluasi, serta visualisasi.
- Unsupervised Learning dengan algoritma **ST-DBSCAN** untuk klastering spasio-temporal
  dan **SKATER** untuk klastering spasial berbasis graf, lengkap dengan pemilihan
  fitur, parameter, keanggotaan klaster, metrik evaluasi, dan visualisasi.
- Evaluasi otomatis: Akurasi, Presisi, Recall, dan F1-Score untuk klasifikasi;
  R², MAE, dan RMSE untuk regresi; Silhouette Score dan Davies-Bouldin untuk klastering.
- Results: menampilkan hasil supervised dan unsupervised, tabel, visualisasi, serta
  unduhan hasil prediksi atau klaster dalam format CSV.

---

## Halaman

| Halaman | Fungsi |
| --- | --- |
| **Home** | Deskripsi singkat aplikasi, panduan langkah, fitur model, kartu tim pengembang, dan navigasi ke modul analisis |
| **Upload Data** | Unggah dataset CSV, validasi batas file, kartu statistik dasar, pratinjau data, dan penjelajah kolom |
| **Supervised Learning** | Pilih tipe tugas dan algoritma, pilih target dan fitur, atur parameter serta proporsi data latih dan uji, latih model, lalu tampilkan prediksi, metrik, dan visualisasi |
| **Unsupervised Learning** | Pilih algoritma, pilih fitur atau atribut dan parameter, latih model, lalu tampilkan keanggotaan klaster, metrik evaluasi, dan visualisasi |
| **Results** | Menampilkan hasil analisis terbaru supervised dan unsupervised, tabel, visualisasi, serta unduhan CSV prediksi atau klaster |

---

## Tim Pengembang

| Nama | NIM | Peran | Deskripsi |
| --- | --- | --- | --- |
| Farrel Pandyatama Ismail | 24031030037 | The Leader | Mengawal arah proyek, menyelaraskan ekspektasi pemangku kepentingan, dan memastikan dashboard selaras dengan visi bisnis. |
| Amalia Tetra Sahara | 24031030034 | The Strategist | Menerjemahkan masalah bisnis menjadi metrik utama dan memastikan setiap visualisasi mendorong keputusan yang berdampak. |
| Ridho Adhirangga Satryatama | 24031030011 | The Designer | Merancang antarmuka, hierarki visual, dan alur interaksi agar dashboard intuitif, estetis, dan mudah dipahami. |
| Alfina Rahmayanti | 24031030017 | The Architect | Membangun fondasi teknis, data modeling, dan optimasi query agar pemrosesan data cepat, akurat, dan stabil. |
| Syamaidzar Alisandaru Ar Rozin | 24031030051 | The Survivor | Menangani masalah mendesak, data kotor, perubahan kebutuhan mendadak, dan keterbatasan sumber daya agar dashboard tetap rilis tepat waktu. |

---

## Instalasi

Prasyarat: **Python 3.10+** dan `pip`.

```bash
# 1. Masuk ke folder proyek
cd ml-studio-streamlit

# 2. Buat virtual environment, disarankan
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
├── app.py                       # Aplikasi utama: UI, halaman, dan alur analisis
├── models/
│   ├── __init__.py
│   ├── xgboost_module.py        # Logika XGBoost untuk klasifikasi dan regresi
│   ├── rf_module.py             # Logika Random Forest untuk klasifikasi dan regresi
│   ├── stdbscan_module.py       # Logika ST-DBSCAN untuk klastering spasio-temporal
│   └── skater_module.py         # Logika SKATER untuk klastering spasial
├── assets/
│   ├── logo.png                 # Logo Analytic ways
│   └── preview-home.png         # Pratinjau halaman Home untuk README
├── .streamlit/
│   └── config.toml              # Tema ungu Streamlit
├── requirements.txt             # Dependensi Python
└── README.md                    # Dokumentasi
```

Dependensi utama pada `requirements.txt`: `streamlit`, `pandas`, `numpy`,
`scikit-learn`, `plotly`, `xgboost`, dan `scipy`.

---

## Algoritma dan Pelatihan Model

Semua model dilatih di dalam dashboard dari dataset yang diunggah. Pengguna membuka
**Supervised Learning** untuk klasifikasi atau regresi, dan **Unsupervised Learning**
untuk klastering.

| Tipe Tugas | Algoritma | Parameter yang bisa diatur |
| --- | --- | --- |
| **Klasifikasi** | XGBoost `XGBClassifier` | `n_estimators`, `max_depth`, `learning_rate` |
| **Klasifikasi** | Random Forest `RandomForestClassifier` | `n_estimators`, `max_depth` |
| **Klasifikasi** | SVM `SVC` | Nilai C, kernel `rbf` / `linear` / `poly` |
| **Regresi** | XGBoost `XGBRegressor` | `n_estimators`, `max_depth`, `learning_rate` |
| **Regresi** | Random Forest `RandomForestRegressor` | `n_estimators`, `max_depth` |
| **Regresi** | SVM `SVR` | Nilai C, epsilon |
| **Klastering** | ST-DBSCAN | Kolom koordinat dan waktu, `eps1` spasial, `eps2` jam, `min_pts` |
| **Klastering** | SKATER | Kolom koordinat dan atribut, jumlah klaster `k`, tetangga KNN, ukuran minimum klaster, mode geografis haversine, kriteria pemotongan SSD atau jarak centroid, sumber graf KNN atau kolom tetangga |

### Cara Melatih Model

1. Buka halaman **Upload Data**, unggah dataset CSV, lalu periksa statistik,
   pratinjau, serta penjelajah kolom.
2. Buka **Supervised Learning** untuk klasifikasi atau regresi:
   - Pilih **Tipe Tugas Model**: **Klasifikasi** atau **Regresi**, lalu pilih
     **Algoritma**: XGBoost, Random Forest, atau SVM.
   - Pilih **Variabel Target** dan **Variabel Fitur**. Untuk regresi, target
     dibatasi ke kolom numerik.
   - Atur **Parameter model** dan **Proporsi data uji**. Nilai default 20%.
   - Klik **Latih & Analisis Model**. Prediksi, metrik, dan visualisasi langsung
     tampil dan tersimpan di halaman **Results**.
3. Buka **Unsupervised Learning** untuk klastering:
   - Pilih **Algoritma Clustering**: **ST-DBSCAN** atau **SKATER**.
   - **ST-DBSCAN**: pilih kolom koordinat Y untuk latitude, koordinat X untuk
     longitude, dan variabel waktu. Nilai awal `eps1` dan `eps2` disarankan otomatis
     dari sebaran data dan bisa diubah, bersama `min_pts`.
   - **SKATER**: pilih kolom koordinat Y dan X serta atribut numerik, lalu atur
     jumlah klaster `k`, jumlah tetangga KNN, ukuran minimum klaster, mode koordinat
     geografis, kriteria pemotongan edge, dan sumber hubungan ketetanggaan dari
     koordinat atau dari kolom daftar tetangga di CSV.
   - Klik **Latih & Analisis Model**. Keanggotaan klaster, metrik, dan visualisasi
     langsung tampil dan tersimpan di halaman **Results**.
4. Buka **Results** untuk melihat hasil supervised dan unsupervised, lalu unduh
   hasil prediksi atau klaster dalam format CSV.

### Cara Dashboard Mengevaluasi

- **Klasifikasi dan regresi**: data dibagi menjadi data latih dan data uji, default
  80% / 20%, dengan stratifikasi untuk klasifikasi. Preprocessing `SimpleImputer`
  median ditambah `StandardScaler` untuk SVM dibungkus dalam pipeline dan hanya
  dilatih dari data latih, sehingga evaluasi tidak bocor. XGBoost dan Random Forest
  tidak memerlukan penskalaan fitur.
- **Klasifikasi**: dievaluasi dengan Akurasi, Presisi Macro, Recall Macro,
  F1-Score Macro, dan confusion matrix. Target teks ditangani otomatis, XGBoost
  memakai `LabelEncoder`.
- **Regresi**: dievaluasi dengan R², MAE, RMSE, dan rata-rata aktual.
- **Tabel hasil supervised** menampilkan prediksi untuk seluruh baris dataset,
  sedangkan metrik dihitung pada data uji.
- **ST-DBSCAN**: menampilkan jumlah klaster, jumlah dan persentase titik noise,
  Silhouette Score, Davies-Bouldin, peta sebaran spasial, distribusi temporal, dan
  tabel hasil berlabel klaster. Silhouette dan Davies-Bouldin dihitung tanpa noise
  bila ada minimal 2 klaster non-noise.
- **SKATER**: menampilkan jumlah klaster, Silhouette Score, Davies-Bouldin Index,
  Calinski-Harabasz, peta sebaran klaster dengan opsi garis MST, grafik pemilihan
  jumlah klaster `k`, tabel profil rata-rata atribut tiap klaster, dan unduhan CSV.

---

## Catatan Penting

- **Variabel fitur harus numerik**. Dashboard mengonversinya ke `float` sebelum
  melatih model supervised.
- Nilai kosong pada fitur diisi otomatis dengan **median** kolom. Baris dengan target
  kosong dilewati saat pelatihan supervised.
- Dataset supervised minimal **10 baris**. Untuk klasifikasi, setiap kelas sebaiknya
  punya cukup anggota agar stratifikasi dan evaluasi berjalan baik.
- **ST-DBSCAN** membutuhkan minimal 2 kolom numerik untuk koordinat dan 1 kolom waktu
  yang bisa diparse sebagai tanggal atau waktu, serta minimal 5 baris valid setelah
  pembersihan nilai kosong dan tanggal.
- **SKATER** membutuhkan minimal 3 kolom numerik: 2 koordinat dan minimal 1 atribut,
  serta minimal 10 baris valid setelah menghapus missing value. Koordinat harus dalam
  derajat, latitude −90..90 dan longitude −180..180, bila mode haversine aktif.
- Pelatihan supervised baru menggantikan hasil supervised sebelumnya. Pelatihan
  unsupervised baru menggantikan hasil unsupervised sebelumnya. Keduanya tampil di
  halaman **Results**. Mengunggah dataset baru mereset seluruh hasil analisis.

---

## Palet Warna dan Gaya Desain

Dashboard memakai gaya **Claymorphism** 3D: kartu dan tombol berbentuk empuk seperti
tanah liat dengan bayangan timbul dan cekung, sudut membulat besar, serta warna solid
tanpa gradasi. Palet warna diambil dari ungu Siril.

| Peran | Warna |
| --- | --- |
| Ungu utama | `#794D8F` |
| Ungu sedang | `#9B6DB0` |
| Ungu lembut | `#BA8FCC` |
| Ungu pastel | `#D8B3E6` |
| Ungu sangat muda | `#E9CEF2` |
| Latar kartu | `#F5E3FA` |
| Latar halaman | `#FDF5FF` |
| Putih | `#FFFFFF` |
| Aksen tambahan | `#A678C2`, `#C79BE3`, `#8B5CA6` |

Animasi halaman memakai GSAP untuk efek muncul saat elemen terlihat di layar.
