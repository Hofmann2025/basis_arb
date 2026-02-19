from __future__ import annotations

import time
from datetime import date, datetime, timedelta
from typing import Literal

import httpx
import pandas as pd

from config import get_config
from data.storage import save_parquet, load_parquet, get_latest_date


MONTH_CODES = {"H": 3, "M": 6, "U": 9, "Z": 12}
MONTH_TO_CODE = {3: "H", 6: "M", 9: "U", 12: "Z"}

POLYGON_BASE = "https://api.polygon.io"
RATE_LIMIT_PAUSE = 12.5  # free tier: 5 calls/min


def _api_key() -> str:
    return get_config("polygon_api_key")


def _third_friday(year: int, month: int) -> date:
    first_day = date(year, month, 1)
    weekday = first_day.weekday()  # 0=Mon ... 4=Fri
    first_friday = first_day + timedelta(days=(4 - weekday) % 7)
    return first_friday + timedelta(weeks=2)


def get_expiry_date(contract_code: str) -> date:
    """
    Parse ES futures contract code and return expiry date.
    e.g. "ESH2025" -> 2025-03-21 (third Friday of March 2025)
    """
    code = contract_code.upper().replace("I:", "")
    if code.startswith("ES"):
        code = code[2:]

    month_letter = code[0]
    year = int(code[1:])

    if month_letter not in MONTH_CODES:
        raise ValueError(f"Unknown month code: {month_letter}")

    month = MONTH_CODES[month_letter]
    return _third_friday(year, month)


def generate_contract_codes(start_year: int, end_year: int) -> list[dict]:
    """Generate ES futures contract metadata for a date range."""
    contracts = []
    for year in range(start_year, end_year + 1):
        for code, month in sorted(MONTH_CODES.items(), key=lambda x: x[1]):
            ticker = f"ES{code}{year}"
            expiry = _third_friday(year, month)
            contracts.append({
                "ticker": ticker,
                "polygon_ticker": f"I:ES{code}{year}",
                "month_code": code,
                "month": month,
                "year": year,
                "expiry_date": expiry,
            })
    return contracts


def get_active_contracts(as_of_date: date, n_contracts: int = 3) -> list[dict]:
    """Get the N nearest active (not yet expired) quarterly contracts."""
    all_contracts = generate_contract_codes(
        as_of_date.year - 1, as_of_date.year + 2
    )
    future_contracts = [
        c for c in all_contracts if c["expiry_date"] > as_of_date
    ]
    future_contracts.sort(key=lambda c: c["expiry_date"])
    return future_contracts[:n_contracts]


def _fetch_aggs(
    ticker: str,
    timespan: Literal["day", "minute"],
    from_date: str,
    to_date: str,
    multiplier: int = 1,
    limit: int = 50000,
) -> pd.DataFrame:
    """Fetch aggregated bars from Polygon.io with pagination."""
    all_results = []
    api_key = _api_key()

    url = (
        f"{POLYGON_BASE}/v2/aggs/ticker/{ticker}/range"
        f"/{multiplier}/{timespan}/{from_date}/{to_date}"
    )
    params = {
        "adjusted": "true",
        "sort": "asc",
        "limit": limit,
        "apiKey": api_key,
    }

    max_retries = 5
    retries = 0

    while url:
        response = httpx.get(url, params=params, timeout=30)

        if response.status_code == 429:
            retries += 1
            if retries > max_retries:
                raise RuntimeError(
                    f"Polygon API rate limit exceeded after {max_retries} retries"
                )
            time.sleep(RATE_LIMIT_PAUSE)
            continue

        retries = 0
        response.raise_for_status()
        data = response.json()

        results = data.get("results", [])
        if not results:
            break

        all_results.extend(results)

        next_url = data.get("next_url")
        if next_url:
            url = next_url
            params = {"apiKey": api_key}
        else:
            url = None

        time.sleep(0.25)

    if not all_results:
        return pd.DataFrame()

    df = pd.DataFrame(all_results)
    df = df.rename(columns={
        "t": "timestamp",
        "o": "open",
        "h": "high",
        "l": "low",
        "c": "close",
        "v": "volume",
        "vw": "vwap",
        "n": "num_trades",
    })
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df["timestamp"] = df["timestamp"].dt.tz_convert("US/Eastern").dt.tz_localize(None)
    df = df.set_index("timestamp").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df


def download_es_contract(
    contract: dict,
    timespan: Literal["day", "minute"] = "day",
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Download data for a single ES futures contract."""
    ticker = contract["polygon_ticker"]
    if start_date is None:
        start_date = "2015-01-01"
    if end_date is None:
        end_date = date.today().isoformat()

    storage_name = f"{contract['ticker']}_{timespan}"
    existing = load_parquet("futures", storage_name)

    if existing is not None and not existing.empty:
        latest = existing.index.max()
        incremental_start = (latest + timedelta(days=1)).strftime("%Y-%m-%d")
        if incremental_start >= end_date:
            return existing
        start_date = incremental_start

    df = _fetch_aggs(ticker, timespan, start_date, end_date)

    if df.empty:
        return existing if existing is not None else pd.DataFrame()

    if existing is not None and not existing.empty:
        df = pd.concat([existing, df])
        df = df[~df.index.duplicated(keep="last")].sort_index()

    save_parquet(df, "futures", storage_name)
    return df


def download_spy(
    timespan: Literal["day", "minute"] = "day",
    start_date: str = "2015-01-01",
    end_date: str | None = None,
) -> pd.DataFrame:
    """Download SPY ETF data."""
    if end_date is None:
        end_date = date.today().isoformat()

    storage_name = f"SPY_{timespan}"
    existing = load_parquet("spy", storage_name)

    actual_start = start_date
    if existing is not None and not existing.empty:
        latest = existing.index.max()
        actual_start = (latest + timedelta(days=1)).strftime("%Y-%m-%d")
        if actual_start >= end_date:
            return existing

    df = _fetch_aggs("SPY", timespan, actual_start, end_date)

    if df.empty:
        return existing if existing is not None else pd.DataFrame()

    if existing is not None and not existing.empty:
        df = pd.concat([existing, df])
        df = df[~df.index.duplicated(keep="last")].sort_index()

    save_parquet(df, "spy", storage_name)
    return df


def download_spy_dividends() -> pd.DataFrame:
    """Download SPY dividend history from Polygon.io."""
    api_key = _api_key()
    all_results = []
    url = f"{POLYGON_BASE}/v3/reference/dividends"
    params = {
        "ticker": "SPY",
        "limit": 1000,
        "apiKey": api_key,
    }

    max_retries = 5
    retries = 0

    while url:
        response = httpx.get(url, params=params, timeout=30)

        if response.status_code == 429:
            retries += 1
            if retries > max_retries:
                raise RuntimeError(
                    f"Polygon API rate limit exceeded after {max_retries} retries"
                )
            time.sleep(RATE_LIMIT_PAUSE)
            continue

        retries = 0
        response.raise_for_status()
        data = response.json()

        results = data.get("results", [])
        all_results.extend(results)

        next_url = data.get("next_url")
        if next_url:
            url = next_url
            params = {"apiKey": api_key}
        else:
            url = None

        time.sleep(0.25)

    if not all_results:
        return pd.DataFrame()

    df = pd.DataFrame(all_results)
    df["ex_dividend_date"] = pd.to_datetime(df["ex_dividend_date"])
    df["pay_date"] = pd.to_datetime(df.get("pay_date"))
    df = df.rename(columns={"cash_amount": "amount"})
    df = df.sort_values("ex_dividend_date").reset_index(drop=True)

    save_parquet(df, "dividends", "spy_dividends")
    return df


def download_all_futures(
    start_year: int = 2015,
    end_year: int | None = None,
    timespan: Literal["day", "minute"] = "day",
) -> dict[str, pd.DataFrame]:
    """Download data for all ES quarterly contracts in a year range."""
    if end_year is None:
        end_year = date.today().year + 1

    contracts = generate_contract_codes(start_year, end_year)
    results = {}

    for contract in contracts:
        expiry = contract["expiry_date"]
        if expiry < date(start_year, 1, 1):
            continue
        if expiry > date.today() + timedelta(days=365):
            continue

        listing_start = date(expiry.year - 1, expiry.month, 1).isoformat()
        end = min(expiry + timedelta(days=1), date.today()).isoformat()

        try:
            df = download_es_contract(
                contract,
                timespan=timespan,
                start_date=listing_start,
                end_date=end,
            )
            if not df.empty:
                results[contract["ticker"]] = df
                print(f"  Downloaded {contract['ticker']}: {len(df)} bars")
        except Exception as e:
            print(f"  Failed {contract['ticker']}: {e}")

        time.sleep(0.5)

    return results
