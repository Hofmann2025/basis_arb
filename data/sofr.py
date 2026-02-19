from __future__ import annotations

from datetime import date

import httpx
import pandas as pd

from data.storage import save_parquet, load_parquet


NY_FED_SOFR_URL = (
    "https://markets.newyorkfed.org/api/rates/secured/sofr/search.json"
)


def download_sofr(
    start_date: str = "2015-01-01",
    end_date: str | None = None,
) -> pd.DataFrame:
    """
    Download SOFR rates from the NY Fed API.
    Returns DataFrame with 'date' index and 'rate' column (decimal form).
    """
    if end_date is None:
        end_date = date.today().isoformat()

    params = {
        "startDate": start_date,
        "endDate": end_date,
    }

    response = httpx.get(NY_FED_SOFR_URL, params=params, timeout=30)
    response.raise_for_status()
    data = response.json()

    records = data.get("refRates", [])
    if not records:
        return pd.DataFrame()

    rows = []
    for record in records:
        rows.append({
            "date": record["effectiveDate"],
            "rate_pct": float(record["percentRate"]),
        })

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df["rate"] = df["rate_pct"] / 100.0
    df = df.set_index("date").sort_index()
    df = df[["rate", "rate_pct"]]

    save_parquet(df, "sofr", "sofr_daily")
    return df


def load_sofr() -> pd.DataFrame | None:
    return load_parquet("sofr", "sofr_daily")


def get_sofr_series(
    start_date: str = "2015-01-01",
    end_date: str | None = None,
) -> pd.Series:
    """
    Get a SOFR rate series with forward-fill for non-trading days.
    Returns a Series indexed by calendar date with rate in decimal form.
    """
    df = load_sofr()
    if df is None:
        df = download_sofr(start_date, end_date)

    if df.empty:
        return pd.Series(dtype=float)

    if end_date is None:
        end_date = date.today().isoformat()

    full_range = pd.date_range(start=start_date, end=end_date, freq="D")
    rate_series = df["rate"].reindex(full_range).ffill()
    rate_series.index.name = "date"
    return rate_series
