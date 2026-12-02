"""Writes data/ai4i2020.csv in the exact UCI AI4I 2020 schema.

The UCI dataset is itself synthetic and its generating rules are public, so this script
re-creates a statistically similar table (10,000 rows, same columns, same 5 failure modes).
To use the REAL data, download ai4i2020.csv from
https://archive.ics.uci.edu/dataset/601 and overwrite data/ai4i2020.csv - nothing else changes.
"""
import os
import numpy as np
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "ai4i2020.csv")


def generate(n=10000, seed=42):
    rng = np.random.default_rng(seed)
    typ = rng.choice(["L", "M", "H"], n, p=[0.6, 0.3, 0.1])
    air = np.empty(n)
    air[0] = 298.1
    for i in range(1, n):  # slow random walk, mean-reverting around 300 K
        air[i] = air[i - 1] + rng.normal(0, 0.25) + 0.02 * (300 - air[i - 1])
    air = np.round(np.clip(air, 295.3, 304.5), 1)
    proc = np.round(air + 10 + rng.normal(0, 1, n), 1)
    rpm = np.clip(np.round(rng.normal(1540, 180, n)), 1168, 2886).astype(int)
    # torque is negatively coupled with speed (as in the real data) -> power stays near ~6.4 kW
    torque = np.round(np.clip(rng.normal(40, 7, n) - 0.035 * (rpm - 1540), 3.8, 76.6), 1)
    wear = np.minimum(253, rng.integers(0, 254, n) * rng.uniform(0.6, 1.0, n)).astype(int)
    power = torque * rpm * 2 * np.pi / 60
    lim = pd.Series(typ).map({"L": 11000, "M": 12000, "H": 13000}).values

    twf = ((wear >= 200) & (wear <= 240) & (rng.random(n) < 0.04)) | ((wear > 240) & (rng.random(n) < 0.1))
    hdf = ((proc - air) < 8.6) & (rpm < 1380)
    pwf = (power < 3500) | (power > 9000)
    osf = wear * torque > lim
    rnf = rng.random(n) < 0.001
    fail = twf | hdf | pwf | osf | rnf
    return pd.DataFrame({
        "UDI": np.arange(1, n + 1),
        "Product ID": [f"{t}{47000 + i}" for i, t in enumerate(typ)],
        "Type": typ, "Air temperature [K]": air, "Process temperature [K]": proc,
        "Rotational speed [rpm]": rpm, "Torque [Nm]": torque, "Tool wear [min]": wear,
        "Machine failure": fail.astype(int), "TWF": twf.astype(int), "HDF": hdf.astype(int),
        "PWF": pwf.astype(int), "OSF": osf.astype(int), "RNF": rnf.astype(int)})


if __name__ == "__main__":
    df = generate()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"wrote {os.path.abspath(OUT)}: {len(df)} rows, failure rate {df['Machine failure'].mean():.2%}")
    print(df[["TWF", "HDF", "PWF", "OSF", "RNF"]].sum().to_dict())
