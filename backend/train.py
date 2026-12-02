"""Train + evaluate LR / DT / RF / SVM, pick alert threshold, save artefacts and metrics."""
import json
import warnings
warnings.filterwarnings("ignore")
import os
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (confusion_matrix, f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import cross_val_predict, cross_validate, train_test_split, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import db
from features import FEATURES, engineer

ART = os.path.join(db.ROOT, "data", "model.joblib")
METRICS = os.path.join(db.ROOT, "data", "metrics.json")
SEED = 42


def candidates():
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=5, class_weight="balanced", random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
                                                n_jobs=-1, random_state=SEED),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=SEED)),
    }


def main():
    db.init_db()
    df = db.load_dataset()
    X, y = engineer(df), df["machine_failure"].values
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    results, fitted, curves = [], {}, {}
    for name, model in candidates().items():
        cvr = cross_validate(model, Xtr, ytr, cv=cv, scoring=["recall", "precision", "f1", "roc_auc"], n_jobs=-1)
        model.fit(Xtr, ytr)
        p = model.predict_proba(Xte)[:, 1]
        pred = (p >= 0.5).astype(int)
        fpr, tpr, _ = roc_curve(yte, p)
        idx = np.linspace(0, len(fpr) - 1, min(80, len(fpr))).astype(int)
        curves[name] = {"fpr": fpr[idx].round(4).tolist(), "tpr": tpr[idx].round(4).tolist()}
        results.append({
            "model": name,
            "cv_recall": round(float(cvr["test_recall"].mean()), 4), "cv_f1": round(float(cvr["test_f1"].mean()), 4),
            "cv_roc_auc": round(float(cvr["test_roc_auc"].mean()), 4),
            "recall": round(recall_score(yte, pred), 4), "precision": round(precision_score(yte, pred, zero_division=0), 4),
            "f1": round(f1_score(yte, pred), 4), "roc_auc": round(roc_auc_score(yte, p), 4)})
        fitted[name] = model
        print(results[-1])

    best = max(results, key=lambda r: r["cv_roc_auc"])["model"]
    bm = fitted[best]

    # maintenance alert threshold: chosen on out-of-fold train probabilities (maximise F2 = recall-weighted)
    oof = cross_val_predict(candidates()[best], Xtr, ytr, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
    f2 = []
    for t in grid:
        pr, rc = precision_score(ytr, oof >= t, zero_division=0), recall_score(ytr, oof >= t)
        f2.append(5 * pr * rc / (4 * pr + rc) if (4 * pr + rc) else 0)
    thr = float(grid[int(np.argmax(f2))])

    pte = bm.predict_proba(Xte)[:, 1]
    table = [{"t": float(t), "precision": round(precision_score(yte, pte >= t, zero_division=0), 4),
              "recall": round(recall_score(yte, pte >= t), 4), "f1": round(f1_score(yte, pte >= t), 4),
              "alerts": int((pte >= t).sum())} for t in grid]
    tn, fp, fn, tp = confusion_matrix(yte, (pte >= thr).astype(int)).ravel()

    rf = fitted["Random Forest"]
    imp = sorted(zip(FEATURES, rf.feature_importances_.round(4).tolist()), key=lambda x: -x[1])

    # regression part: remaining-useful-life proxy (253 - tool wear) from the other signals
    Xr = X.drop(columns=["tool_wear", "wear_torque"])
    rtr, rte, ytr_r, yte_r = train_test_split(Xr, 253 - df["tool_wear"], test_size=0.3, random_state=SEED)
    reg = {}
    for n, m in {"Linear Regression": LinearRegression(),
                 "Random Forest Regressor": RandomForestRegressor(200, min_samples_leaf=5, n_jobs=-1, random_state=SEED)}.items():
        m.fit(rtr, ytr_r); pr = m.predict(rte)
        reg[n] = {"mae": round(mean_absolute_error(yte_r, pr), 3),
                  "rmse": round(float(np.sqrt(mean_squared_error(yte_r, pr))), 3), "r2": round(r2_score(yte_r, pr), 4)}

    metrics = {"classification": results, "best_model": best, "threshold": thr, "threshold_table": table,
               "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp), "threshold": thr},
               "roc": curves, "importance": imp, "regression_rul": reg,
               "split": {"train": len(Xtr), "test": len(Xte), "failure_rate": round(float(y.mean()), 4)}}
    joblib.dump({"model": bm, "name": best, "threshold": thr}, ART)
    json.dump(metrics, open(METRICS, "w"), indent=1)
    conn = db.connect()
    conn.execute("INSERT INTO model_runs(best_model, threshold, metrics_json) VALUES (?,?,?)",
                 (best, thr, json.dumps({"classification": results})))
    conn.commit(); conn.close()
    print(f"best={best} threshold={thr}  confusion tn={tn} fp={fp} fn={fn} tp={tp}")


if __name__ == "__main__":
    main()
