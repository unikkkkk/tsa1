from dataclasses import dataclass

import numpy as np

from config import EXP_SCALE, NORMAL_MEAN, NORMAL_SIGMA, SYNTHETIC_MODELS, TREND_COEFFS
from stats import compare, describe, fit_polynomial, indexed, r_squared


@dataclass(frozen=True)
class SyntheticRun:
    key:    str
    noise:  np.ndarray
    ideal:  np.ndarray
    sample: np.ndarray
    fitted: np.ndarray
    coeffs: np.ndarray


def generate_noise(law: str, n: int, rng: np.random.Generator) -> np.ndarray:
    if law == "normal":
        return rng.normal(NORMAL_MEAN, NORMAL_SIGMA, n)
    return rng.exponential(EXP_SCALE, n)


def theoretical_moments(law: str) -> dict[str, float]:
    if law == "normal":
        return {"mean": NORMAL_MEAN, "var": NORMAL_SIGMA ** 2, "std": NORMAL_SIGMA}
    return {"mean": EXP_SCALE, "var": EXP_SCALE ** 2, "std": EXP_SCALE}


def theoretical_pdf(law: str, x: np.ndarray) -> np.ndarray:
    if law == "normal":
        norm = NORMAL_SIGMA * np.sqrt(2 * np.pi)
        return np.exp(-(x - NORMAL_MEAN) ** 2 / (2 * NORMAL_SIGMA ** 2)) / norm
    return np.where(x >= 0, np.exp(-x / EXP_SCALE) / EXP_SCALE, 0.0)


def build_trend(t: np.ndarray, coeffs: tuple[float, ...]) -> np.ndarray:
    return np.polynomial.polynomial.polyval(t, coeffs)


def run_synthetic(t: np.ndarray, rng: np.random.Generator) -> list[SyntheticRun]:
    runs = []
    for key, spec in SYNTHETIC_MODELS.items():
        trend_coeffs = TREND_COEFFS[spec["trend"]]
        noise = generate_noise(spec["noise"], len(t), rng)
        ideal = build_trend(t, trend_coeffs)
        sample = ideal + noise
        coeffs, fitted = fit_polynomial(t, sample, len(trend_coeffs) - 1)
        runs.append(SyntheticRun(key, noise, ideal, sample, fitted, coeffs))
    return runs


def verify_synthetic(run: SyntheticRun) -> dict:
    spec = SYNTHETIC_MODELS[run.key]
    moments = theoretical_moments(spec["noise"])
    target_coeffs = np.array(TREND_COEFFS[spec["trend"]])
    target_coeffs[0] += moments["mean"]
    residual_target = {"mean": 0.0, "var": moments["var"], "std": moments["std"]}
    return {
        "noise_law":    spec["noise"],
        "trend":        spec["trend"],
        "noise":        compare(describe(run.noise), moments),
        "residuals":    compare(describe(run.sample - run.fitted), residual_target),
        "trend_coeffs": compare(indexed(run.coeffs, "a"), indexed(target_coeffs, "a")),
        "r2":           round(r_squared(run.sample, run.fitted), 4),
    }
