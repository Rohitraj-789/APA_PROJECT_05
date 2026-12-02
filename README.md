# Industrial Machine Failure Prediction for Predictive Maintenance
Applied Predictive Analysis – Project 17 (AI4I 2020, Classification + Regression)

## Run
# AI4I Predictive Maintenance

## Machine Learning Based Predictive Maintenance System

[![Deploy Frontend to GitHub Pages](https://github.com/Rohitraj-789/APA_PROJECT_05/actions/workflows/deploy-pages.yml/badge.svg)](https://github.com/Rohitraj-789/APA_PROJECT_05/actions/workflows/deploy-pages.yml)

[![Live Demo](https://img.shields.io/badge/Live-Dashboard-brightgreen)](https://rohitraj-789.github.io/APA_PROJECT_05/)

### Project Overview

An AI-based predictive maintenance application
that uses machine learning to predict potential
industrial equipment failures.

### Technologies Used

- Python
- Flask
- Pandas
- NumPy
- Scikit-learn
- HTML
- CSS
- JavaScript

### Live Demo

🚀 [Launch Live Dashboard](https://rohitraj-789.github.io/APA_PROJECT_05/)

### GitHub Repository

[View Source Code](https://github.com/Rohitraj-789/APA_PROJECT_05)



## Run
```bash
pip install -r requirements.txt
python backend/app.py          # first start builds the DB and trains the models (~1 min)
# open http://127.0.0.1:5000
```
Manual steps (optional): `python backend/generate_data.py` → `python backend/db.py` → `python backend/train.py`

## Structure
| Path | Purpose |
|---|---|
| `data/ai4i2020.csv` | Dataset (UCI schema) |
| `data/maintenance.db` | SQLite: `dataset`, `readings`, `predictions`, `model_runs` |
| `backend/features.py` | Feature engineering: temp gap, power (W), wear×torque |
| `backend/train.py` | LR / Decision Tree / Random Forest / SVM, 5-fold CV, threshold selection, RUL regression |
| `backend/app.py` | Flask REST API + serves the frontend |
| `frontend/index.html` | Dashboard (EDA), model comparison, predict form, threshold slider, history |

## API
`GET /api/summary` · `GET /api/distribution?feature=` · `GET /api/metrics` · `POST /api/predict` · `GET|DELETE /api/history` · `POST /api/retrain`

## IMPORTANT – dataset
The sandbox that built this had no internet, so `data/ai4i2020.csv` was **regenerated from the published AI4I failure rules**
(same columns, 10,000 rows, 5 failure modes, ~4% failures; the real set has 3.39%). **Replace it with the real file** from
https://archive.ics.uci.edu/dataset/601 , delete `data/maintenance.db`, `data/model.joblib`, `data/metrics.json`, and run again.
Report your paper/viva numbers only from the real dataset.

## Mapping to the project sheet
EDA ✔ (dashboard) · cleaning ✔ (`db.init_db`) · feature engineering ✔ · LR/DT/RF/SVM ✔ · Recall/F1/ROC-AUC/Precision ✔ ·
class imbalance ✔ (`class_weight`) · feature importance ✔ · maintenance alert thresholds ✔ · regression ✔ (RUL proxy) · CV ✔ · confusion matrix + ROC ✔.
