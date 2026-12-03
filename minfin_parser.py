import pandas as pd
import requests
from bs4 import BeautifulSoup

from config import INFLATION_CACHE, INFLATION_URL, REQUEST_TIMEOUT, USER_AGENT


def _parse_table(html: str) -> pd.DataFrame:
    table = BeautifulSoup(html, "html.parser").find("table")
    rows = []
    for tr in table.find_all("tr"):
        cells = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
        if not cells or not cells[0].isdigit():
            continue
        for month, raw in enumerate(cells[1:13], start=1):
            if raw:
                rows.append({"year": int(cells[0]), "month": month,
                             "cpi_mom": float(raw.replace(",", "."))})
    df = pd.DataFrame(rows).sort_values(["year", "month"]).reset_index(drop=True)
    df["price_index"] = (100 * (df["cpi_mom"] / 100).cumprod()).round(4)
    return df


def fetch_inflation(use_cache: bool = True) -> pd.DataFrame:
    if use_cache and INFLATION_CACHE.exists():
        print(f"[INFO] Loading cached inflation data from {INFLATION_CACHE.name}")
        return pd.read_csv(INFLATION_CACHE, sep=";", encoding="utf-8")
    r = requests.get(INFLATION_URL, headers={"User-Agent": USER_AGENT}, timeout=REQUEST_TIMEOUT)
    r.raise_for_status()
    df = _parse_table(r.text)
    df.to_csv(str(INFLATION_CACHE), sep=";", index=False, encoding="utf-8")
    print(f"[OK] Parsed {len(df)} months from {INFLATION_URL}")
    return df
