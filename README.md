# Prediksi Risiko Stroke

Aplikasi web Flask untuk memprediksi risiko stroke dari data pasien memakai dua model: Logistic Regression dan Random Forest. Dibuat untuk latihan akademik mata kuliah Pembelajaran Mesin, **bukan alat diagnosis medis**.

## Anggota Kelompok

| No. | Nama | NRP |
|:---:|---|:---:|
| 1 | Rozaq Nafiul Hafidz | 5024241072 |
| 2 | M. Rasyha Syauqi Islam | 5024241066 |

## Struktur Folder

```
proyek_stroke/
├── app.py              # server Flask dan endpoint API
├── requirements.txt    # daftar library
├── model/
│   ├── metadata.json   # urutan fitur, kategori valid, threshold, versi library
│   ├── model_lr.joblib # pipeline Logistic Regression
│   └── model_rf.joblib # pipeline Random Forest
└── templates/
    └── index.html      # halaman web
```

## Cara Menjalankan

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Buka http://127.0.0.1:5000 di browser. Jalankan dari folder proyek, karena `app.py` membaca folder `model/` dengan path relatif.

## Input

| Fitur | Nilai |
|---|---|
| gender | Male, Female, Other |
| age | 0–120 |
| hypertension | 0 atau 1 |
| heart_disease | 0 atau 1 |
| ever_married | Yes, No |
| work_type | Private, Self-employed, Govt_job, children, Never_worked |
| Residence_type | Urban, Rural |
| avg_glucose_level | 40–400 |
| bmi | 10–100 |
| smoking_status | never smoked, formerly smoked, smokes, Unknown |

## Model

| Kode | Model | Threshold |
|---|---|:---:|
| `lr` | Logistic Regression | 0.4 |
| `rf` | Random Forest | 0.3 |

Model menghasilkan peluang stroke. Jika peluang lebih besar atau sama dengan threshold, hasilnya "Berisiko Stroke". Jika tidak, hasilnya "Risiko Rendah (Tidak Stroke)".

## API

`GET /api/info` mengembalikan daftar model beserta threshold dan versi library.

`POST /api/prediksi` menerima JSON:

```json
{
  "model": "lr",
  "gender": "Male",
  "age": 55,
  "hypertension": 0,
  "heart_disease": 0,
  "ever_married": "Yes",
  "work_type": "Private",
  "Residence_type": "Urban",
  "avg_glucose_level": 105.5,
  "bmi": 27.5,
  "smoking_status": "never smoked"
}
```

Respons sukses:

```json
{
  "nama_model": "Logistic Regression",
  "threshold": 0.4,
  "peluang_stroke": 0.12,
  "label": "Risiko Rendah (Tidak Stroke)"
}
```

Jika input tidak valid, server membalas status 400 dengan isi `{"galat": "..."}`.

## Versi Library

Model dilatih dengan Python 3.13, scikit-learn 1.6.1, pandas 2.2.3, dan numpy 2.4.6. Gunakan versi yang sama (lihat `requirements.txt`) supaya file `.joblib` bisa dimuat dengan benar.

## Link Google Colab
https://colab.research.google.com/drive/1NoXXgElFdbc5cRgWubppioH1DBs7vsRu?usp=sharing

## Link Drive Demo
https://drive.google.com/drive/folders/1tpTFYNR_8g1jL-b6VdJgaLz5gP7I4X3X?usp=sharing
