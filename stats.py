import numpy as np


def describe(x: np.ndarray) -> dict[str, float]:
    mean = float(np.mean(x))
    var = float(np.mean((x - mean) ** 2))
    return {"n": int(len(x)), "mean": mean, "var": var, "std": float(np.sqrt(var))}


def shape(x: np.ndarray) -> dict[str, float]:
    centered = x - np.mean(x)
    std = float(np.std(x))
    return {
        "skewness":        float(np.mean(centered ** 3) / std ** 3),
        "excess_kurtosis": float(np.mean(centered ** 4) / std ** 4 - 3),
        "autocorr_lag1":   float(np.corrcoef(x[:-1], x[1:])[0, 1]),
    }


def fit_polynomial(t: np.ndarray, y: np.ndarray, degree: int) -> tuple[np.ndarray, np.ndarray]:
    scale = float(np.max(np.abs(t)))
    F = np.vander(t / scale, degree + 1, increasing=True)
    c_unit = np.linalg.inv(F.T @ F) @ F.T @ y
    return c_unit / scale ** np.arange(degree + 1), F @ c_unit


def r_squared(y: np.ndarray, fitted: np.ndarray) -> float:
    ss_res = float(np.sum((y - fitted) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return 1.0 - ss_res / ss_tot


def round_sig(x: float) -> float:
    return float(f"{x:.6g}")


def rounded(stats: dict[str, float]) -> dict[str, float]:
    return {k: v if isinstance(v, int) else round_sig(v) for k, v in stats.items()}


def compare(estimate: dict[str, float], target: dict[str, float]) -> dict[str, dict]:
    result = {}
    for name, target_value in target.items():
        diff = abs(estimate[name] - target_value)
        result[name] = {
            "target":        round_sig(target_value),
            "estimate":      round_sig(estimate[name]),
            "abs_error":     round_sig(diff),
            "rel_error_pct": round(diff / abs(target_value) * 100, 3) if target_value else None,
        }
    return result


def indexed(values: np.ndarray, prefix: str) -> dict[str, float]:
    return {f"{prefix}{i}": float(v) for i, v in enumerate(values)}
