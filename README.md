# Capstone Project — Analisis Faktor Risiko Diabetes (BRFSS 2015)

Proyek ini menganalisis faktor-faktor risiko diabetes menggunakan data survei kesehatan **BRFSS 2015** (Behavioral Risk Factor Surveillance System). Analisis mencakup eksplorasi data, visualisasi, hingga pemodelan machine learning untuk mengklasifikasikan individu berisiko diabetes.

---

## Deskripsi Singkat Proyek

Proyek ini menjawab tiga pertanyaan bisnis utama:

1. **Gaya Hidup** — Faktor mana (BMI, aktivitas fisik, buah & sayur, alkohol, merokok) yang paling membedakan penderita diabetes dari yang sehat?
2. **Sosial-Ekonomi** — Seberapa besar pengaruh pendapatan dan pendidikan terhadap akses layanan kesehatan dan risiko diabetes?
3. **Komorbiditas** — Bagaimana kombinasi hipertensi, kolesterol tinggi, dan riwayat penyakit jantung memengaruhi probabilitas diabetes?

Model akhir menggunakan **XGBoost (binary classification)** dengan threshold 0.65, mencapai akurasi ~80% dan recall kelas Berisiko 61%.

---

## Struktur Proyek

```
capstone-diabetes/
├── Capstone_Project_DS.ipynb        # Notebook utama (EDA + Modeling)
├── requirements.txt                 # Dependensi Python
├── .env.example                     # Template environment (jika diperlukan)
├── .gitignore                       # File yang dikecualikan dari git
├── README.md                        # Dokumentasi proyek
└── data/
    └── diabetes_012_health_indicators_BRFSS2015.csv   # (tidak di-commit, unduh manual)
```

---

## Petunjuk Setup Environment

### Prasyarat
- Python 3.8 atau lebih baru
- pip

### Langkah-langkah

**1. Clone repositori**
```bash
git clone https://github.com/username/capstone-diabetes.git
cd capstone-diabetes
```

**2. Buat virtual environment**
```bash
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows
```

**3. Install dependensi**
```bash
pip install -r requirements.txt
```

**4. Siapkan dataset**

- Unduh dataset dari [Kaggle — Diabetes Health Indicators Dataset](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset)
- Letakkan file `diabetes_012_health_indicators_BRFSS2015.csv` di dalam folder `data/`
- Sesuaikan path pada notebook (Cell "Gathering Data"):
  ```python
  # Ubah dari:
  df = pd.read_csv(r'C:\Users\rezam\Documents\diabetes_012_health_indicators_BRFSS2015.csv')
  # Menjadi:
  df = pd.read_csv('data/diabetes_012_health_indicators_BRFSS2015.csv')
  ```

**5. (Opsional) Konfigurasi environment variable**
```bash
cp .env.example .env
# Edit file .env sesuai kebutuhan
```

---

## Tautan Model ML

Model yang digunakan dalam proyek ini adalah **XGBoost** dan **Random Forest** dari library `scikit-learn` dan `xgboost` — tidak ada model pre-trained eksternal yang perlu diunduh.

Model dilatih langsung dari notebook dengan menjalankan seluruh sel pada bagian **Data Preprocessing** dan **Modeling**. Jika ingin menyimpan model yang sudah dilatih:

```python
import joblib
joblib.dump(xgb_model, 'xgb_model.pkl')   # Simpan
xgb_model = joblib.load('xgb_model.pkl')  # Load
```

---

## Cara Menjalankan Aplikasi

### Opsi 1: Jupyter Notebook (Rekomendasi)

```bash
jupyter notebook Capstone_Project_DS.ipynb
```

Jalankan sel secara berurutan dari atas ke bawah (**Kernel → Restart & Run All**).

### Opsi 2: JupyterLab

```bash
jupyter lab Capstone_Project_DS.ipynb
```

### Urutan Eksekusi Notebook

| Bagian | Deskripsi |
|--------|-----------|
| Import Library | Load semua dependensi |
| Data Wrangling | Load CSV, cleaning, type casting |
| Eksplorasi Data | EDA 3 pertanyaan bisnis + visualisasi |
| Data Preprocessing | Scaling, SMOTE, feature engineering |
| Modeling | Random Forest → XGBoost → threshold tuning |

---

## Dependensi

Lihat [`requirements.txt`](requirements.txt). Install dengan:

```bash
pip install -r requirements.txt
```

| Library | Kegunaan |
|---------|----------|
| `pandas` | Manipulasi data |
| `numpy` | Komputasi numerik |
| `matplotlib` & `seaborn` | Visualisasi |
| `scikit-learn` | Preprocessing, Random Forest, metrics |
| `imbalanced-learn` | SMOTE + RandomUnderSampler |
| `xgboost` | Model klasifikasi final |

---

## Key Findings

| Temuan | Detail |
|--------|--------|
| Faktor gaya hidup terkuat | BMI — penderita diabetes rata-rata +5 poin lebih tinggi |
| Faktor sosial-ekonomi | Prevalensi diabetes 2.9× lebih tinggi pada kelompok income rendah |
| Komorbiditas tertinggi | Kombinasi 3 kondisi → risiko 37.9% (~9× baseline 4.3%) |
| Fitur terpenting di model | `HighBP` (importance score 0.58) |

---
