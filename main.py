import argparse
import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import (
    OUTPUT_DIR, OUTPUT_FILES, SEED, SAMPLE_SIZE, HIST_BINS,
    SYNTHETIC_MODELS, OSCHADBANK_COLUMNS, OSCHADBANK_TITLES, INFLATION_RUNS, INFLATION_SHOWN_RUNS,
)
from data_model import SyntheticRun, run_synthetic, verify_synthetic, theoretical_pdf
from real_data import load_oschadbank, analyse_oschadbank
from minfin_parser import fetch_inflation
from inflation_model import InflationModel, build_model, verify_model


def _save_json(payload: dict, key: str) -> None:
    OUTPUT_FILES[key].write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Saved {OUTPUT_FILES[key]}")


def _save_csv(df: pd.DataFrame, key: str) -> None:
    df.to_csv(str(OUTPUT_FILES[key]), sep=";", index=False, encoding="utf-8")
    print(f"[OK] Saved {OUTPUT_FILES[key]} ({len(df)} rows)")


def _save_plot(fig: plt.Figure, key: str) -> None:
    fig.tight_layout()
    fig.savefig(str(OUTPUT_FILES[key]), dpi=150)
    plt.close(fig)
    print(f"[OK] Saved {OUTPUT_FILES[key]}")


def _save_synthetic_samples(t: np.ndarray, runs: list[SyntheticRun]) -> None:
    df = pd.DataFrame({"t": t})
    for run in runs:
        df[f"{run.key}_trend"]  = run.ideal
        df[f"{run.key}_noise"]  = run.noise
        df[f"{run.key}_sample"] = run.sample
    _save_csv(df.round(6), "synthetic_samples")


def _plot_noise_hist(runs: list[SyntheticRun]) -> None:
    fig, axes = plt.subplots(1, len(runs), figsize=(12, 4.5))
    for ax, run in zip(axes, runs):
        law = SYNTHETIC_MODELS[run.key]["noise"]
        x = np.linspace(run.noise.min(), run.noise.max(), 400)
        ax.hist(run.noise, bins=HIST_BINS, density=True, color="#3a7bd5", alpha=0.6, label="вибірка")
        ax.plot(x, theoretical_pdf(law, x), color="#e53935", label="теоретична щільність")
        ax.set_title("Нормальна похибка" if law == "normal" else "Експоненційна похибка")
        ax.set_xlabel("значення похибки"); ax.set_ylabel("щільність"); ax.legend()
    _save_plot(fig, "noise_hist")


def _plot_synthetic(t: np.ndarray, runs: list[SyntheticRun]) -> None:
    fig, axes = plt.subplots(len(runs), 1, figsize=(11, 8))
    for ax, run in zip(axes, runs):
        ax.plot(t, run.sample, color="#9e9e9e", linewidth=0.4, label="вибірка")
        ax.plot(t, run.ideal, color="#e53935", linewidth=1.5, label="ідеальний тренд")
        ax.plot(t, run.fitted, color="#3a7bd5", linewidth=1.2, linestyle="--", label="тренд МНК")
        ax.set_title(SYNTHETIC_MODELS[run.key]["title"])
        ax.set_xlabel("t"); ax.set_ylabel("y(t)"); ax.legend()
    _save_plot(fig, "synthetic_chart")


def _plot_residual_hist(runs: list[SyntheticRun]) -> None:
    fig, axes = plt.subplots(1, len(runs), figsize=(12, 4.5))
    for ax, run in zip(axes, runs):
        ax.hist(run.sample - run.fitted, bins=HIST_BINS, color="#3a7bd5", alpha=0.7)
        ax.set_title(f"Залишки після МНК: {SYNTHETIC_MODELS[run.key]['title'].lower()}", fontsize=10)
        ax.set_xlabel("залишок"); ax.set_ylabel("кількість")
    _save_plot(fig, "residual_hist")


def _plot_oschadbank(raw: pd.DataFrame, clean: pd.DataFrame, trends: dict[str, np.ndarray]) -> None:
    days = np.linspace(0, raw["days"].max(), 400)
    dates = raw["timestamp"].iloc[0] + pd.to_timedelta(days, unit="D")
    fig, axes = plt.subplots(len(OSCHADBANK_COLUMNS), 1, figsize=(11, 9), sharex=True)
    for ax, column in zip(axes, OSCHADBANK_COLUMNS):
        part = clean[clean["indicator"] == column]
        trend = np.polynomial.polynomial.polyval(days, trends[column])
        ax.plot(part["timestamp"], part["value"], "o", color="#9e9e9e", markersize=2.5, label="дані")
        ax.plot(dates, trend, color="#e53935", label="квадратичний тренд МНК")
        ax.set_title(f"{OSCHADBANK_TITLES[column]}, USD"); ax.set_ylabel("грн"); ax.legend()
    axes[-1].set_xlabel("дата")
    _save_plot(fig, "oschadbank_chart")


def _plot_oschadbank_hist(clean: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, len(OSCHADBANK_COLUMNS), figsize=(13, 4.2))
    for ax, column in zip(axes, OSCHADBANK_COLUMNS):
        residuals = clean.loc[clean["indicator"] == column, "residual"]
        ax.hist(residuals, bins=HIST_BINS, color="#3a7bd5", alpha=0.7)
        ax.set_title(f"{OSCHADBANK_TITLES[column]}: залишки після тренду", fontsize=10)
        ax.set_xlabel("відхилення, грн"); ax.set_ylabel("кількість")
    _save_plot(fig, "oschadbank_hist")


def _plot_inflation_trend(model: InflationModel) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.8))
    left.plot(model.dates, model.index, color="#9e9e9e", linewidth=1.5, label="індекс цін")
    left.plot(model.dates, model.trend, color="#e53935", label="експоненційний тренд МНК")
    left.set_title("Індекс споживчих цін (грудень 1999 = 100)")
    left.set_xlabel("дата"); left.set_ylabel("індекс"); left.legend()
    right.plot(model.dates, np.log(model.index), color="#9e9e9e", linewidth=1.5, label="ln індексу")
    right.plot(model.dates, np.log(model.trend), color="#e53935", label="лінійний тренд МНК")
    right.set_title("Логарифм індексу цін")
    right.set_xlabel("дата"); right.set_ylabel("ln індексу"); right.legend()
    _save_plot(fig, "inflation_chart")


def _plot_inflation_synthetic(model: InflationModel) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.8))
    for run in model.index_runs[:INFLATION_SHOWN_RUNS]:
        left.plot(model.dates, run, color="#3a7bd5", linewidth=0.5, alpha=0.4)
    left.plot([], [], color="#3a7bd5", linewidth=0.8,
              label=f"синтезовані реалізації ({INFLATION_SHOWN_RUNS} з {INFLATION_RUNS})")
    left.plot(model.dates, model.index_runs.mean(axis=0), color="#3a7bd5", linewidth=2,
              linestyle="--", label="середнє реалізацій")
    left.plot(model.dates, model.index, color="#e53935", linewidth=2, label="реальні дані")
    left.set_title("Реальний і синтезовані індекси цін")
    left.set_xlabel("дата"); left.set_ylabel("індекс"); left.legend()
    bins = np.histogram_bin_edges(np.concatenate([model.growth, model.growth_runs.ravel()]), HIST_BINS)
    right.hist(model.growth_runs.ravel(), bins=bins, density=True, color="#3a7bd5", alpha=0.5,
               label="синтезовані")
    right.hist(model.growth, bins=bins, density=True, color="#9e9e9e", alpha=0.7, label="реальні")
    right.set_title("Розподіл місячного логарифмічного приросту цін")
    right.set_xlabel("ln(ІСЦ / 100)"); right.set_ylabel("щільність"); right.legend()
    _save_plot(fig, "inflation_synthetic")


def _print_summary(synthetic_stats: dict, oschadbank_stats: dict, inflation_stats: dict) -> None:
    print("\nSummary")
    for key, item in synthetic_stats.items():
        var = item["residuals"]["var"]
        print(f"  {key}: residual var={var['estimate']} (target {var['target']}, "
              f"{var['rel_error_pct']}%)")
    for column, item in oschadbank_stats["indicators"].items():
        print(f"  {column}: mean={item['levels']['mean']} "
              f"residual std={item['residuals']['std']} R2={item['r2']}")
    trend = inflation_stats["trend"]
    print(f"  Inflation: {inflation_stats['months']} months, "
          f"growth {trend['annual_growth_pct']}%/year, R2(log)={trend['r2_log']}")
    print("Output files:")
    for path in OUTPUT_FILES.values():
        if isinstance(path, Path) and path.exists():
            print(f"  [OK] {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="ЛР1: отримання та підготовка часових рядів")
    parser.add_argument("--no-cache", action="store_true", help="заново парсити сайт Мінфіну")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    t = np.arange(SAMPLE_SIZE, dtype=float)
    runs = run_synthetic(t, rng)
    synthetic_stats = {run.key: verify_synthetic(run) for run in runs}
    _save_synthetic_samples(t, runs)
    _save_json(synthetic_stats, "synthetic_stats")
    _plot_noise_hist(runs)
    _plot_synthetic(t, runs)
    _plot_residual_hist(runs)

    raw = load_oschadbank()
    clean, trends, oschadbank_stats = analyse_oschadbank(raw)
    _save_csv(clean.round({"days": 4, "value": 4, "trend": 4, "residual": 4}), "oschadbank_clean")
    _save_json(oschadbank_stats, "oschadbank_stats")
    _plot_oschadbank(raw, clean, trends)
    _plot_oschadbank_hist(clean)

    inflation = fetch_inflation(use_cache=not args.no_cache)
    model = build_model(inflation, rng)
    inflation_stats = verify_model(inflation, model)
    _save_csv(inflation, "inflation_data")
    _save_json(inflation_stats, "inflation_stats")
    _plot_inflation_trend(model)
    _plot_inflation_synthetic(model)

    _print_summary(synthetic_stats, oschadbank_stats, inflation_stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
