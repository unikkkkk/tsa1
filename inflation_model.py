from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import INFLATION_BASE, INFLATION_RUNS
from stats import compare, describe, fit_polynomial, r_squared, rounded, shape, round_sig


@dataclass(frozen=True)
class InflationModel:
    t:           np.ndarray
    dates:       pd.Series
    index:       np.ndarray
    coeffs:      np.ndarray
    trend:       np.ndarray
    growth:      np.ndarray
    growth_runs: np.ndarray
    index_runs:  np.ndarray


def exponential_trend(t: np.ndarray, index: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    coeffs, log_fitted = fit_polynomial(t, np.log(index), 1)
    return coeffs, np.exp(log_fitted)


def simulate_index(growth_mean: float, growth_std: float, months: int,
                   rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    growth = rng.normal(growth_mean, growth_std, (INFLATION_RUNS, months))
    return growth, INFLATION_BASE * np.exp(np.cumsum(growth, axis=1))


def _mean_shape(runs: np.ndarray) -> dict[str, float]:
    per_run = [shape(run) for run in runs]
    return {k: float(np.mean([s[k] for s in per_run])) for k in per_run[0]}


def build_model(df: pd.DataFrame, rng: np.random.Generator) -> InflationModel:
    t = np.arange(len(df), dtype=float)
    index = df["price_index"].to_numpy()
    growth = np.log(df["cpi_mom"].to_numpy() / 100)
    growth_stats = describe(growth)
    growth_runs, index_runs = simulate_index(growth_stats["mean"], growth_stats["std"], len(t), rng)
    dates = pd.to_datetime(pd.DataFrame({"year": df["year"], "month": df["month"], "day": 1}))
    coeffs, trend = exponential_trend(t, index)
    return InflationModel(t, dates, index, coeffs, trend, growth, growth_runs, index_runs)


def verify_model(df: pd.DataFrame, model: InflationModel) -> dict:
    run_coeffs = np.array([exponential_trend(model.t, run)[0] for run in model.index_runs])
    growth_stats = describe(model.growth)
    final_runs = model.index_runs[:, -1]
    return {
        "months":      len(df),
        "period":      f"{df['year'].iloc[0]}-{df['month'].iloc[0]:02d}.."
                       f"{df['year'].iloc[-1]}-{df['month'].iloc[-1]:02d}",
        "cpi_mom":     rounded(describe(df["cpi_mom"].to_numpy())),
        "log_growth":  rounded(growth_stats),
        "price_index": rounded(describe(model.index)),
        "trend": {
            "c0":                round_sig(model.coeffs[0]),
            "c1":                round_sig(model.coeffs[1]),
            "annual_growth_pct": round((np.exp(12 * model.coeffs[1]) - 1) * 100, 2),
            "r2_log":            round(r_squared(np.log(model.index), np.log(model.trend)), 4),
        },
        "verification": {
            "runs":         INFLATION_RUNS,
            "log_growth":   compare(describe(model.growth_runs.ravel()),
                                    {k: growth_stats[k] for k in ("mean", "var", "std")}),
            "trend_coeffs": compare({"c0": run_coeffs[:, 0].mean(), "c1": run_coeffs[:, 1].mean()},
                                    {"c0": model.coeffs[0], "c1": model.coeffs[1]}),
            "shape": {
                "real":      rounded(shape(model.growth)),
                "synthetic": rounded(_mean_shape(model.growth_runs)),
            },
            "final_index": {
                "real":           round_sig(model.index[-1]),
                "synthetic_mean": round_sig(final_runs.mean()),
                "synthetic_p5":   round_sig(np.percentile(final_runs, 5)),
                "synthetic_p95":  round_sig(np.percentile(final_runs, 95)),
            },
        },
    }
