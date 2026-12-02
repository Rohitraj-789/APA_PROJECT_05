"""SQLite layer: schema + dataset loader."""
import os
import sqlite3
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DB_PATH = os.path.join(ROOT, "data", "maintenance.db")
CSV_PATH = os.path.join(ROOT, "data", "ai4i2020.csv")

SCHEMA = """
CREATE TABLE IF NOT EXISTS dataset (
  udi INTEGER PRIMARY KEY, product_id TEXT, type TEXT CHECK(type IN ('L','M','H')),
  air_temp REAL, process_temp REAL, rpm REAL, torque REAL, tool_wear REAL,
  machine_failure INTEGER, twf INTEGER, hdf INTEGER, pwf INTEGER, osf INTEGER, rnf INTEGER);
CREATE TABLE IF NOT EXISTS model_runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT, trained_at TEXT DEFAULT CURRENT_TIMESTAMP,
  best_model TEXT, threshold REAL, metrics_json TEXT);
CREATE TABLE IF NOT EXISTS readings (
  id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
  machine_id TEXT, type TEXT, air_temp REAL, process_temp REAL, rpm REAL, torque REAL, tool_wear REAL);
CREATE TABLE IF NOT EXISTS predictions (
  id INTEGER PRIMARY KEY AUTOINCREMENT, reading_id INTEGER REFERENCES readings(id),
  model TEXT, probability REAL, threshold REAL, alert_level TEXT, drivers TEXT);
"""

COLS = {"UDI": "udi", "Product ID": "product_id", "Type": "type", "Air temperature [K]": "air_temp",
        "Process temperature [K]": "process_temp", "Rotational speed [rpm]": "rpm", "Torque [Nm]": "torque",
        "Tool wear [min]": "tool_wear", "Machine failure": "machine_failure", "TWF": "twf", "HDF": "hdf",
        "PWF": "pwf", "OSF": "osf", "RNF": "rnf"}


def connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(reload=False):
    conn = connect()
    conn.executescript(SCHEMA)
    n = conn.execute("SELECT COUNT(*) FROM dataset").fetchone()[0]
    if reload or n == 0:
        df = pd.read_csv(CSV_PATH).rename(columns=COLS)[list(COLS.values())]
        df = df.dropna().drop_duplicates("udi")          # data cleaning step
        conn.execute("DELETE FROM dataset")
        df.to_sql("dataset", conn, if_exists="append", index=False)
        conn.commit()
    conn.close()


def load_dataset() -> pd.DataFrame:
    conn = connect()
    df = pd.read_sql("SELECT * FROM dataset", conn)
    conn.close()
    return df


if __name__ == "__main__":
    init_db(reload=True)
    print("database ready:", DB_PATH)
