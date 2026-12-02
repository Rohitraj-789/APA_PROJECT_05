"""Shared feature engineering (used by training and by the API)."""
import numpy as np
import pandas as pd

TYPE_CODE = {"L": 0, "M": 1, "H": 2}
WEAR_TORQUE_LIMIT = {"L": 11000, "M": 12000, "H": 13000}  # OSF rule from dataset docs
FEATURES = ["type_code", "air_temp", "process_temp", "rpm", "torque", "tool_wear",
            "temp_diff", "power_w", "wear_torque"]


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """df needs: type, air_temp, process_temp, rpm, torque, tool_wear."""
    X = pd.DataFrame(index=df.index)
    X["type_code"] = df["type"].map(TYPE_CODE)
    X["air_temp"] = df["air_temp"]
    X["process_temp"] = df["process_temp"]
    X["rpm"] = df["rpm"]
    X["torque"] = df["torque"]
    X["tool_wear"] = df["tool_wear"]
    X["temp_diff"] = df["process_temp"] - df["air_temp"]            # heat dissipation
    X["power_w"] = df["torque"] * df["rpm"] * 2 * np.pi / 60        # mechanical power
    X["wear_torque"] = df["tool_wear"] * df["torque"]               # overstrain
    return X[FEATURES]


def risk_drivers(r: dict) -> list:
    """Human-readable rule checks based on the AI4I failure-mode definitions."""
    out = []
    power = r["torque"] * r["rpm"] * 2 * np.pi / 60
    wear, typ = r["tool_wear"], r["type"]
    if wear >= 200:
        out.append(f"Tool wear {wear:.0f} min is in the 200-240 min tool-wear-failure zone")
    if (r["process_temp"] - r["air_temp"]) < 8.6 and r["rpm"] < 1380:
        out.append("Low temperature gap (<8.6 K) with low speed (<1380 rpm): heat-dissipation risk")
    if power < 3500 or power > 9000:
        out.append(f"Power {power:.0f} W is outside the safe 3500-9000 W band")
    lim = WEAR_TORQUE_LIMIT[typ]
    if wear * r["torque"] > lim:
        out.append(f"Wear x torque = {wear * r['torque']:.0f} exceeds the {lim} overstrain limit for type {typ}")
    return out
