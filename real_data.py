import numpy as np
import pandas as pd

from config import OSCHADBANK_COLUMNS, OSCHADBANK_FILE, REAL_TREND_DEGREE
from stats import describe, fit_polynomial, r_squared, rounded, round_sig


def load_oschadbank() -> pd.DataFrame:
    if not OSCHADBANK_FILE.exists():
        raise FileNotFoundError(f"{OSCHADBANK_FILE} missing")
    df = pd.read_excel(OSCHADBANK_FILE)
    df["timestamp"] = pd.to_datetime(df["Дата"] + " " + df["Час"], format="%d.%m.%Y %H:%M:%S")
    df["days"] = (df["timestamp"] - df["timestamp"].iloc[0]).dt.total_seconds() / 86400
    print(f"[INFO] Loaded {len(df)} Oschadbank records from {OSCHADBANK_FILE.name}")
    return df


def _indicator_series(df: pd.DataFrame, column: str) -> tuple[pd.DataFrame, np.ndarray]:
    valid = df[df[column] > 0]
    coeffs, fitted = fit_polynomial(valid["days"].to_numpy(), valid[column].to_numpy(),
                                    REAL_TREND_DEGREE)
    return pd.DataFrame({
        "indicator": column,
        "timestamp": valid["timestamp"],
        "days":      valid["days"],
        "value":     valid[column],
        "trend":     fitted,
        "residual":  valid[column] - fitted,
    }).reset_index(drop=True), coeffs


def analyse_oschadbank(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict]:
    frames, trends = [], {}
    payload = {"records": len(df), "trend_degree": REAL_TREND_DEGREE, "indicators": {}}
    for column in OSCHADBANK_COLUMNS:
        series, coeffs = _indicator_series(df, column)
        removed = len(df) - len(series)
        frames.append(series)
        trends[column] = coeffs
        values, trend = series["value"].to_numpy(), series["trend"].to_numpy()
        payload["indicators"][column] = {
            "removed_zeros": removed,
            "levels":        rounded(describe(values)),
            "residuals":     rounded(describe(values - trend)),
            "trend_coeffs":  [round_sig(c) for c in coeffs],
            "r2":            round(r_squared(values, trend), 4),
        }
        print(f"[INFO] {column}: {len(series)} points, {removed} zero records removed")
    return pd.concat(frames, ignore_index=True), trends, payload
