"""Flask backend: REST API + static frontend.   Run:  python backend/app.py"""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import db
from features import engineer, risk_drivers
import train

FRONT = os.path.join(db.ROOT, "frontend")
app = Flask(__name__, static_folder=FRONT, static_url_path="")


def ensure_ready():
    if not os.path.exists(db.CSV_PATH):
        import generate_data
        df = generate_data.generate()
        os.makedirs(os.path.dirname(db.CSV_PATH), exist_ok=True)
        df.to_csv(db.CSV_PATH, index=False)
    db.init_db()
    if not (os.path.exists(train.ART) and os.path.exists(train.METRICS)):
        train.main()


ensure_ready()
BUNDLE = joblib.load(train.ART)
METRICS = json.load(open(train.METRICS))

RANGES = {"air_temp": (280, 320), "process_temp": (280, 330), "rpm": (500, 4000),
          "torque": (0, 120), "tool_wear": (0, 400)}


def alert_level(p, thr):
    return "ALERT" if p >= thr else ("WATCH" if p >= thr / 2 else "NORMAL")


@app.get("/")
def index():
    return send_from_directory(FRONT, "index.html")


@app.get("/api/summary")
def summary():
    df = db.load_dataset()
    fx = engineer(df)
    corr = pd.concat([fx, df["machine_failure"]], axis=1).corr()["machine_failure"].drop("machine_failure")
    by_type = df.groupby("type")["machine_failure"].agg(["count", "sum", "mean"]).reset_index()
    return jsonify({
        "rows": len(df), "failures": int(df.machine_failure.sum()),
        "failure_rate": round(float(df.machine_failure.mean()), 4),
        "imbalance_ratio": round(float((1 - df.machine_failure.mean()) / df.machine_failure.mean()), 1),
        "by_type": [{"type": r["type"], "count": int(r["count"]), "failures": int(r["sum"]),
                     "rate": round(float(r["mean"]), 4)} for _, r in by_type.iterrows()],
        "modes": {k: int(df[k.lower()].sum()) for k in ["TWF", "HDF", "PWF", "OSF", "RNF"]},
        "correlation": {k: round(float(v), 3) for k, v in corr.sort_values(key=abs, ascending=False).items()},
        "describe": df[["air_temp", "process_temp", "rpm", "torque", "tool_wear"]].describe().round(2).to_dict(),
    })


@app.get("/api/distribution")
def distribution():
    f = request.args.get("feature", "tool_wear")
    if f not in RANGES:
        return jsonify(error="unknown feature"), 400
    df = db.load_dataset()
    edges = np.histogram_bin_edges(df[f], bins=20)
    ok, _ = np.histogram(df.loc[df.machine_failure == 0, f], bins=edges)
    bad, _ = np.histogram(df.loc[df.machine_failure == 1, f], bins=edges)
    return jsonify({"feature": f, "edges": edges.round(2).tolist(), "normal": ok.tolist(), "failure": bad.tolist()})


@app.get("/api/metrics")
def metrics():
    return jsonify(METRICS)


@app.post("/api/predict")
def predict():
    d = request.get_json(silent=True) or {}
    if d.get("type") not in ("L", "M", "H"):
        return jsonify(error="type must be L, M or H"), 400
    row = {}
    for k, (lo, hi) in RANGES.items():
        try:
            row[k] = float(d[k])
        except (KeyError, TypeError, ValueError):
            return jsonify(error=f"{k} is required and must be a number"), 400
        if not lo <= row[k] <= hi:
            return jsonify(error=f"{k} must be between {lo} and {hi}"), 400
    row["type"] = d["type"]
    thr = METRICS["threshold"]
    p = float(BUNDLE["model"].predict_proba(engineer(pd.DataFrame([row])))[0, 1])
    level, drivers = alert_level(p, thr), risk_drivers(row)
    conn = db.connect()
    cur = conn.execute("INSERT INTO readings(machine_id,type,air_temp,process_temp,rpm,torque,tool_wear) VALUES (?,?,?,?,?,?,?)",
                       (str(d.get("machine_id") or "UNNAMED")[:40], row["type"], row["air_temp"], row["process_temp"],
                        row["rpm"], row["torque"], row["tool_wear"]))
    conn.execute("INSERT INTO predictions(reading_id,model,probability,threshold,alert_level,drivers) VALUES (?,?,?,?,?,?)",
                 (cur.lastrowid, BUNDLE["name"], p, thr, level, json.dumps(drivers)))
    conn.commit(); conn.close()
    return jsonify({"probability": round(p, 4), "threshold": thr, "alert_level": level,
                    "model": BUNDLE["name"], "drivers": drivers,
                    "rul_hint_min": max(0, round(253 - row["tool_wear"]))})


@app.get("/api/history")
def history():
    conn = db.connect()
    rows = conn.execute("""SELECT r.id, r.created_at, r.machine_id, r.type, r.air_temp, r.process_temp, r.rpm, r.torque,
                           r.tool_wear, p.probability, p.alert_level FROM readings r JOIN predictions p ON p.reading_id=r.id
                           ORDER BY r.id DESC LIMIT ?""", (min(int(request.args.get("limit", 25)), 200),)).fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])


@app.delete("/api/history")
def clear_history():
    conn = db.connect()
    conn.execute("DELETE FROM predictions"); conn.execute("DELETE FROM readings")
    conn.commit(); conn.close()
    return jsonify(ok=True)


@app.post("/api/retrain")
def retrain():
    global BUNDLE, METRICS
    train.main()
    BUNDLE, METRICS = joblib.load(train.ART), json.load(open(train.METRICS))
    return jsonify(ok=True, best_model=BUNDLE["name"], threshold=METRICS["threshold"])


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
