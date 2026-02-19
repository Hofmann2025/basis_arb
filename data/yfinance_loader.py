"""
Download real ES futures data from Yahoo Finance (free).

Yahoo provides ES=F (continuous front-month contract) with full OHLCV.
We split it into quarterly contract DataFrames so the engine can
pick the correct front-month contract per day.
"""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import yfinance as yf

from data.downloader import generate_contract_codes, _third_friday
from data.storage import save_parquet, load_parquet


def download_es_continuous(
    start_date: str = "2021-01-01",
    end_date: str | None = None,
) -> pd.DataFrame:
    """Download ES=F continuous contract from Yahoo Finance."""
    if end_date is None:
        end_date = date.today().isoformat()

    df = yf.download(
        "ES=F",
        start=start_date,
        end=end_date,
        progress=False,
        auto_adjust=True,
    )

    if df.empty:
        return df

    # yfinance returns MultiIndex columns with ticker level — flatten
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Normalize column names to lowercase
    df.columns = [c.lower() for c in df.columns]

    # Ensure we have the columns we need
    required = {"open", "high", "low", "close", "volume"}
    if not required.issubset(set(df.columns)):
        raise ValueError(f"Missing columns: {required - set(df.columns)}")

    # Add vwap approximation (HL2 * volume isn't true vwap, but close enough)
    if "vwap" not in df.columns:
        df["vwap"] = (df["high"] + df["low"] + df["close"]) / 3.0

    save_parquet(df, "futures", "ES_continuous_day")
    return df


def split_continuous_to_contracts(
    es_continuous: pd.DataFrame,
    start_year: int = 2021,
    end_year: int = 2025,
    roll_days_before_expiry: int = 5,
) -> dict[str, pd.DataFrame]:
    """
    Split the continuous ES=F data into individual quarterly contract DataFrames.

    Each quarterly contract gets the data from the previous contract's roll date
    up to this contract's roll date. This mirrors how the continuous contract
    rolls from one front-month to the next.
    """
    contracts = generate_contract_codes(start_year, end_year + 1)

    # Filter to relevant contracts and sort by expiry
    contracts = [
        c for c in contracts
        if date(start_year, 1, 1) <= c["expiry_date"] <= date(end_year + 1, 6, 30)
    ]
    contracts.sort(key=lambda c: c["expiry_date"])

    results = {}

    for i, contract in enumerate(contracts):
        expiry = contract["expiry_date"]
        roll_date = expiry - timedelta(days=roll_days_before_expiry)

        # Contract data starts from previous contract's roll date (or data start)
        if i > 0:
            prev_expiry = contracts[i - 1]["expiry_date"]
            prev_roll = prev_expiry - timedelta(days=roll_days_before_expiry)
            # Start a few days before the previous roll to ensure overlap
            contract_start = prev_roll - timedelta(days=5)
        else:
            contract_start = date(start_year, 1, 1)

        # Contract data ends at its own expiry
        contract_end = expiry

        mask = (
            (es_continuous.index >= pd.Timestamp(contract_start))
            & (es_continuous.index <= pd.Timestamp(contract_end))
        )
        contract_df = es_continuous[mask].copy()

        if contract_df.empty:
            continue

        storage_name = f"{contract['ticker']}_day"
        save_parquet(contract_df, "futures", storage_name)
        results[contract["ticker"]] = contract_df

    return results


def download_spy_yfinance(
    start_date: str = "2021-01-01",
    end_date: str | None = None,
) -> pd.DataFrame:
    """Download SPY from Yahoo Finance as fallback."""
    if end_date is None:
        end_date = date.today().isoformat()

    df = yf.download(
        "SPY",
        start=start_date,
        end=end_date,
        progress=False,
        auto_adjust=True,
    )

    if df.empty:
        return df

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.columns = [c.lower() for c in df.columns]

    if "vwap" not in df.columns:
        df["vwap"] = (df["high"] + df["low"] + df["close"]) / 3.0

    save_parquet(df, "spy", "SPY_day")
    return df
