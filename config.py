from pathlib import Path

LAB_DIR    = Path(__file__).parent
DATA_DIR   = LAB_DIR / "data"
OUTPUT_DIR = LAB_DIR / "output"

OSCHADBANK_FILE    = DATA_DIR / "oschadbank_usd.xls"
OSCHADBANK_COLUMNS = ["Купівля", "Продаж", "КурсНбу"]
OSCHADBANK_TITLES  = {"Купівля": "Курс купівлі", "Продаж": "Курс продажу",
                      "КурсНбу": "Офіційний курс НБУ"}
INFLATION_CACHE    = DATA_DIR / "minfin_inflation.csv"

INFLATION_URL   = "https://index.minfin.com.ua/ua/economy/index/inflation/"
REQUEST_TIMEOUT = 20
USER_AGENT      = "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"

SEED        = 42
SAMPLE_SIZE = 10000
HIST_BINS   = 40

NORMAL_MEAN  = 0.0
NORMAL_SIGMA = 5.0
EXP_SCALE    = 5.0

TREND_COEFFS = {
    "linear":    (10.0, 0.002),
    "quadratic": (10.0, 0.0, 5e-7),
}

SYNTHETIC_MODELS = {
    "normal_quadratic": {
        "noise": "normal",
        "trend": "quadratic",
        "title": "Нормальна похибка, квадратичний тренд",
    },
    "exponential_linear": {
        "noise": "exponential",
        "trend": "linear",
        "title": "Експоненційна похибка, лінійний тренд",
    },
}

REAL_TREND_DEGREE = 2

INFLATION_BASE       = 100.0
INFLATION_RUNS       = 500
INFLATION_SHOWN_RUNS = 20

OUTPUT_FILES = {
    "synthetic_samples":   OUTPUT_DIR / "01_synthetic_samples.csv",
    "synthetic_stats":     OUTPUT_DIR / "02_synthetic_stats.json",
    "noise_hist":          OUTPUT_DIR / "03_noise_hist.png",
    "synthetic_chart":     OUTPUT_DIR / "04_synthetic_samples.png",
    "residual_hist":       OUTPUT_DIR / "05_residual_hist.png",
    "oschadbank_clean":    OUTPUT_DIR / "06_oschadbank_clean.csv",
    "oschadbank_stats":    OUTPUT_DIR / "07_oschadbank_stats.json",
    "oschadbank_chart":    OUTPUT_DIR / "08_oschadbank_series.png",
    "oschadbank_hist":     OUTPUT_DIR / "09_oschadbank_hist.png",
    "inflation_data":      OUTPUT_DIR / "10_minfin_inflation.csv",
    "inflation_stats":     OUTPUT_DIR / "11_inflation_stats.json",
    "inflation_chart":     OUTPUT_DIR / "12_inflation_trend.png",
    "inflation_synthetic": OUTPUT_DIR / "13_inflation_synthetic.png",
}
