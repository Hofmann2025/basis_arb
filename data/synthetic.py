"""
Generate synthetic ES futures data from SPY + SOFR for backtesting
when real futures data is unavailable (free Polygon tier).

Approach:
- F_synthetic = SPY*10 + carry_cost - dividends + noise
- noise follows an OU (mean-reverting) process calibrated to
  realistic basis mispricing statistics (~1-3 index points std)
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from data.downloader import generate_contract_codes, _third_friday
from data.storage import save_parquet, load_parquet


def generate_synthetic_futures(
    spy_data: pd.DataFrame,
    sofr_series: pd.Series,
    start_year: int = 2021,
    end_year: int = 2025,
    noise_std: float = 2.5,
    mean_reversion_speed: float = 0.15,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """
    Build synthetic ES futures bar data from SPY + SOFR.

    The mispricing noise is an Ornstein-Uhlenbeck process:
        dx = -theta * x * dt + sigma * dW

    This produces realistic mean-reverting mispricing that the
    arbitrage strategy can trade against.
    """
    rng = np.random.default_rng(seed)
    contracts = generate_contract_codes(start_year, end_year + 1)
    results = {}

    for contract in contracts:
        expiry = contract["expiry_date"]
        if expiry < date(start_year, 1, 1):
            continue
        if expiry > date(end_year + 1, 6, 30):
            continue

        # Contract is actively traded ~3 months before expiry
        listing_start = expiry - timedelta(days=120)
        mask = (
            (spy_data.index >= pd.Timestamp(listing_start))
            & (spy_data.index <= pd.Timestamp(expiry))
        )
        spy_slice = spy_data[mask]

        if spy_slice.empty:
            continue

        n = len(spy_slice)
        # OU process for mispricing noise
        noise = np.zeros(n)
        dt = 1.0 / 252
        for i in range(1, n):
            noise[i] = (
                noise[i - 1]
                - mean_reversion_speed * noise[i - 1] * dt
                + noise_std * np.sqrt(dt) * rng.standard_normal()
            )

        rows = []
        for i, (ts, row) in enumerate(spy_slice.iterrows()):
            spy_close = row["close"]
            s_index = spy_close * 10

            day_date = ts.date() if hasattr(ts, "date") else ts
            days_to_expiry = max((expiry - day_date).days, 0)
            t = days_to_expiry / 365.0

            sofr_val = sofr_series.get(ts, 0.04)
            if pd.isna(sofr_val):
                sofr_val = 0.04

            carry = s_index * sofr_val * t
            # Approximate quarterly dividend: ~$1.50/share/quarter for SPY
            quarterly_div = 1.5 * 10  # in index points
            div_fraction = min(days_to_expiry / 90.0, 1.0)
            div_adjustment = quarterly_div * div_fraction

            fair_price = s_index + carry - div_adjustment
            es_price = fair_price + noise[i]

            rows.append({
                "timestamp": ts,
                "open": es_price - rng.uniform(0, 1),
                "high": es_price + rng.uniform(0.5, 2),
                "low": es_price - rng.uniform(0.5, 2),
                "close": es_price,
                "volume": int(rng.uniform(800_000, 2_000_000)),
                "vwap": es_price + rng.uniform(-0.5, 0.5),
            })

        if not rows:
            continue

        df = pd.DataFrame(rows).set_index("timestamp")
        storage_name = f"{contract['ticker']}_day"
        save_parquet(df, "futures", storage_name)
        results[contract["ticker"]] = df

    return results
