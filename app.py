# app.py - Service inferensi Prediksi Risiko Stroke (Logistic Regression & Random Forest)
import json
import math
import os
import time
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

# Keputusan 1: Muat metadata dan KEDUA pipeline SEKALI saat server menyala
t0 = time.perf_counter()
with open(os.path.join(MODEL_DIR, "metadata.json"), "r", encoding="utf-8") as f:
    META = json.load(f)

MODELS = {
    key: joblib.load(os.path.join(MODEL_DIR, cfg["file"]))
    for key, cfg in META["models"].items()
}
print(f"2 model dimuat dalam {1000 * (time.perf_counter() - t0):.1f} ms", flush=True)

# Rentang validasi fitur numerik
RENTANG_NUM = {
    "age": (0.0, 120.0),
    "avg_glucose_level": (40.0, 400.0),
    "bmi": (10.0, 100.0),
}
FITUR_BINER = {"hypertension", "heart_disease"}
LABEL_KELAS = {0: "Risiko Rendah (Tidak Stroke)", 1: "Berisiko Stroke"}

app = Flask(__name__)


def baca_masukan(data):
    """Keputusan 2: Validasi ketat di server sebelum menyentuh model."""
    if not isinstance(data, dict):
        return None, None, "Isi request harus JSON berbentuk objek."

    model_key = data.get("model")
    if model_key not in MODELS:
        return None, None, "Pilihan model tidak valid (pilih 'lr' atau 'rf')."

    row = {}
    for nama in META["feature_order"]:  # Keputusan 3: Urutan kolom dari metadata.json
        if nama not in data or data[nama] is None or data[nama] == "":
            return None, None, f"Fitur '{nama}' tidak boleh kosong."

        v = data[nama]
        if nama in FITUR_BINER:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or v not in (0, 1):
                return None, None, f"'{nama}' harus bernilai 0 atau 1."
            row[nama] = int(v)
        elif nama in RENTANG_NUM:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                return None, None, f"'{nama}' harus berupa angka valid."
            lo, hi = RENTANG_NUM[nama]
            if not lo <= float(v) <= hi:
                return None, None, f"'{nama}' = {v} di luar rentang wajar [{lo}, {hi}]."
            row[nama] = float(v)
        else:
            valid_vals = META["valid_categories"].get(nama, [])
            if not isinstance(v, str) or v not in valid_vals:
                return None, None, f"'{nama}' tidak valid. Pilihan: {valid_vals}"
            row[nama] = v

    df_input = pd.DataFrame([row], columns=META["feature_order"])
    return model_key, df_input, None


@app.get("/")
def halaman():
    return render_template("index.html")


@app.get("/api/info")
def info():
    return jsonify(
        models=META["models"],
        fitur=META["feature_order"],
        kategori=META["valid_categories"],
        rentang=RENTANG_NUM,
        versi=META["versions"],
    )


@app.post("/api/prediksi")
def api_prediksi():
    model_key, df_input, galat = baca_masukan(request.get_json(silent=True))
    if galat:
        return jsonify(galat=galat), 400

    cfg = META["models"][model_key]
    pipeline = MODELS[model_key]

    t0 = time.perf_counter()
    p = float(pipeline.predict_proba(df_input)[0, 1])
    waktu_ms = 1000 * (time.perf_counter() - t0)

    tau = float(cfg["threshold"])
    kelas = int(p >= tau)
    return jsonify(
        model_key=model_key,
        nama_model=cfg["name"],
        threshold=tau,
        peluang_stroke=p,
        kelas=kelas,
        label=LABEL_KELAS[kelas],
        waktu_model_ms=round(waktu_ms, 3),
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)