import json
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

with open("model/metadata.json", encoding="utf-8") as f:
    meta = json.load(f)

models = {}
for key, cfg in meta["models"].items():
    models[key] = joblib.load("model/" + cfg["file"])

fitur = meta["feature_order"]
angka = {"age": (0, 120), "avg_glucose_level": (40, 400), "bmi": (10, 100)}
biner = ["hypertension", "heart_disease"]


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/info")
def info():
    return jsonify(models=meta["models"], versi=meta["versions"])


@app.post("/api/prediksi")
def prediksi():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(galat="Data harus berupa JSON"), 400

    if data.get("model") not in models:
        return jsonify(galat="Model tidak valid"), 400

    row = {}
    for nama in fitur:
        nilai = data.get(nama)
        if nilai is None or nilai == "":
            return jsonify(galat=nama + " tidak boleh kosong"), 400

        if nama in biner:
            if nilai not in (0, 1):
                return jsonify(galat=nama + " harus 0 atau 1"), 400
        elif nama in angka:
            if not isinstance(nilai, (int, float)):
                return jsonify(galat=nama + " harus berupa angka"), 400
            kecil, besar = angka[nama]
            if nilai < kecil or nilai > besar:
                return jsonify(galat=f"{nama} harus antara {kecil} dan {besar}"), 400
        elif nilai not in meta["valid_categories"][nama]:
            return jsonify(galat=nama + " tidak valid"), 400

        row[nama] = nilai

    df = pd.DataFrame([row], columns=fitur)
    cfg = meta["models"][data["model"]]
    peluang = float(models[data["model"]].predict_proba(df)[0, 1])

    if peluang >= cfg["threshold"]:
        label = "Berisiko Stroke"
    else:
        label = "Risiko Rendah (Tidak Stroke)"

    return jsonify(
        nama_model=cfg["name"],
        threshold=cfg["threshold"],
        peluang_stroke=peluang,
        label=label,
    )


if __name__ == "__main__":
    app.run()
