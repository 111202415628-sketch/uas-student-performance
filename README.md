# UAS Data Mining / Machine Learning

**Klasifikasi Kelulusan Siswa Berdasarkan Faktor Demografis, Keluarga, dan Kebiasaan Belajar Menggunakan Random Forest**

Aplikasi web interaktif untuk membandingkan performa **Random Forest** dan **Decision Tree** dalam memprediksi status kelulusan siswa, menggunakan dataset **Student Performance** (`student-mat.csv`) dari UCI Machine Learning Repository.

## Link Aplikasi (Online)

**https://uas-student-performance.streamlit.app/**

Aplikasi sudah dideploy di Streamlit Community Cloud dan dapat dibuka langsung tanpa instalasi. Cocok digunakan saat presentasi UAS.

---

## 1. Ringkasan Proyek

| Aspek | Keterangan |
|---|---|
| Dataset | Student Performance (`student-mat.csv`), UCI ML Repository |
| Jumlah data | 395 siswa |
| Fitur prediktor | 16 fitur (tanpa G1, G2, G3) |
| Target | `Status_Kelulusan`: **1 = Lulus** jika G3 ≥ 10, **0 = Tidak Lulus** jika G3 < 10 |
| Pembagian data | 80% train (316) : 20% test (79), `random_state=42`, stratified |
| Validasi | 5-fold Stratified Cross-Validation + GridSearchCV |
| Model | Random Forest dan Decision Tree |
| Preprocessing | `ColumnTransformer`: OneHotEncoder untuk kategorikal, passthrough untuk numerik/ordinal |

### Fitur yang digunakan

- **Demografis (3):** `sex`, `age`, `address`
- **Keluarga (6):** `famsize`, `Pstatus`, `Medu`, `Fedu`, `famsup`, `famrel`
- **Kebiasaan Belajar & Sekolah (7):** `studytime`, `failures`, `schoolsup`, `higher`, `internet`, `goout`, `absences`

> Catatan: totalnya 16 fitur. Nilai `G1`, `G2`, dan `G3` tidak dipakai sebagai input agar model tidak mengalami kebocoran informasi dari nilai ujian akhir.

---

## 2. Struktur File

```text
Default Project/
├── app.py                 # Aplikasi Streamlit (4 menu)
├── train_model.py         # Pipeline pelatihan, tuning, evaluasi, dan penyimpanan model
├── model_uas.pkl          # Bundle model + metrik + data (dihasilkan train_model.py)
├── student-mat.csv        # Dataset (diunduh otomatis atau disediakan lokal)
├── requirements.txt       # Dependensi Python
├── README.md              # Dokumentasi ini
└── .streamlit/
    └── config.toml        # Tema Streamlit
```

---

## 3. Cara Menjalankan

### Prasyarat

- Python **3.11+** (diuji pada Python 3.12 dan 3.14)
- Koneksi internet saat pertama kali menjalankan pelatihan (untuk mengunduh dataset)

### Langkah di Windows PowerShell

```powershell
cd "C:\Users\mobil\OneDrive\ドキュメント\Default Project"

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt

python train_model.py
streamlit run app.py
```

Buka alamat yang muncul di terminal, biasanya:

```text
http://localhost:8501
```

### Jika aktivasi virtual environment diblokir

Jalankan sekali per sesi PowerShell:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### Menggunakan Command Prompt (cmd)

```bat
cd /d "C:\Users\mobil\OneDrive\ドキュメント\Default Project"
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

### Jika `model_uas.pkl` belum ada

Aplikasi akan menampilkan petunjuk. Jalankan:

```powershell
python train_model.py
```

Pelatihan akan:

1. Memuat `student-mat.csv` lokal bila tersedia.
2. Bila tidak ada, mengunduh arsip resmi UCI dan mengekstrak `student-mat.csv`.
3. Melatih dan menyetel Random Forest serta Decision Tree.
4. Menyimpan `model_uas.pkl` berisi model, metrik, data bersih, dan feature importance.

---

## 4. Halaman Aplikasi

1. **Overview & Dataset** — judul penelitian, ringkasan metodologi, sitasi, statistik data, tabel interaktif, dan dua grafik eksplorasi.
2. **Perbandingan Algoritma** — tabel metrik, grafik batang berdampingan, dua confusion matrix, dan kesimpulan otomatis.
3. **Faktor Berpengaruh** — peringkat feature importance Random Forest per fitur dan per kelompok faktor.
4. **Simulasi Prediksi** — formulir berbahasa Indonesia, prediksi kedua model, probabilitas Lulus/Tidak Lulus, dan status berwarna.

### Membuka sidebar

Sidebar dapat ditutup. Jika menu navigasi tidak terlihat, klik **ikon panah (`»`) di kiri atas halaman** untuk membukanya kembali.

---

## 5. Hasil Evaluasi

Dievaluasi pada 79 data uji yang tidak dipakai saat pelatihan maupun tuning.

| Metrik | Random Forest | Decision Tree |
|---|---:|---:|
| Akurasi | **70.9%** | 65.8% |
| Presisi (Lulus) | 76.8% | **78.3%** |
| Recall (Lulus) | **81.1%** | 67.9% |
| F1-Score (Lulus) | **78.9%** | 72.7% |
| ROC-AUC | **69.0%** | 66.2% |

**Confusion matrix:**

- Random Forest: `[[13, 13], [10, 43]]` → TN=13, FP=13, FN=10, TP=43
- Decision Tree: `[[16, 10], [17, 36]]` → TN=16, FP=10, FN=17, TP=36

**Kesimpulan:** Random Forest memiliki akurasi lebih tinggi, yaitu **70.9%** berbanding **65.8%** (selisih **5.1 poin persentase**). Random Forest juga lebih baik pada recall dan F1-score, sehingga lebih sedikit siswa Lulus yang salah diprediksi sebagai Tidak Lulus. Namun, Decision Tree sedikit lebih tinggi pada presisi. Karena kelas mayoritas mencapai 67.1%, akurasi perlu dibaca bersama confusion matrix, bukan sebagai satu-satunya ukuran.

**Hyperparameter terbaik:**

- Random Forest: `n_estimators=300`, `max_depth=4`, `min_samples_leaf=1`, `max_features="sqrt"`, `class_weight="balanced"`
- Decision Tree: `criterion="gini"`, `max_depth=5`, `min_samples_leaf=3`, `class_weight="balanced"`

**Feature importance Random Forest (3 teratas):**

1. `failures` — 25.0%
2. `absences` — 13.4%
3. `goout` — 8.9%

**Kontribusi kelompok faktor:**

| Kelompok | Kontribusi |
|---|---:|
| Kebiasaan Belajar & Sekolah | **67.2%** |
| Keluarga | 19.8% |
| Demografis | 13.0% |

Faktor kebiasaan belajar dan sekolah mendominasi model, terutama riwayat kegagalan kelas, ketidakhadiran, dan frekuensi keluar bermain.

---

## 6. Sumber Data & Sitasi

Dataset dimuat dari **UCI Machine Learning Repository**:

- Halaman dataset: <https://archive.ics.uci.edu/dataset/320/student+performance>
- DOI: <https://doi.org/10.24432/C5TG7T>

Sitasi akademik:

> Cortez, P., & Silva, A. M. G. (2008). *Using Data Mining to Predict Secondary School Student Performance.* Proceedings of the 5th FUture BUsiness TEChnology Conference (FUBUTEC 2008), 5–12.

---

## 7. Catatan Akademik

- Feature importance menunjukkan seberapa besar suatu fitur membantu pemisahan kelas **di dalam model ini**, bukan hubungan kausal.
- Evaluasi menggunakan satu pembagian data uji (`random_state=42`) dan belum diuji signifikansi statistik.
- Hasil simulasi bersifat edukatif dan tidak menggantikan asesmen guru atau sekolah.
- Dataset berasal dari dua sekolah di Portugal, sehingga generalisasi ke populasi lain perlu dilakukan dengan hati-hati.

---

## 8. Deployment

| Item | Keterangan |
|---|---|
| Platform | Streamlit Community Cloud |
| URL aplikasi | <https://uas-student-performance.streamlit.app/> |
| Repositori GitHub | <https://github.com/111202415628-sketch/uas-student-performance> |
| Branch | `main` |
| Entry point | `app.py` |
| Python | 3.12 (dipin melalui `requirements.txt`) |

Aplikasi akan otomatis diperbarui setiap kali ada push baru ke branch `main`. Jika aplikasi sedang tidur (sleep) karena tidak diakses lama, cukup buka URL-nya dan tunggu beberapa detik hingga aktif kembali.
