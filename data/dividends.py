from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

from config import get_config
from data.storage import load_parquet


@dataclass(frozen=True)
class DividendEvent:
    ex_date: date
    amount: float


class DividendPredictor:
    """
    Predict future SPY dividends based on historical patterns.

    Uses trailing 4-quarter dividends with a growth rate assumption.
    In backtesting mode, only uses information available at prediction time
    to avoid look-ahead bias.
    """

    def __init__(self, growth_rate: float | None = None):
        self._growth_rate = growth_rate or get_config(
            "basis_arb.dividend_growth_rate", 0.03
        )
        self._div_df: pd.DataFrame | None = None

    def _load_dividends(self) -> pd.DataFrame:
        if self._div_df is not None:
            return self._div_df

        df = load_parquet("dividends", "spy_dividends")
        if df is None:
            raise FileNotFoundError(
                "SPY dividend data not found. Run download_spy_dividends() first."
            )
        if "ex_dividend_date" in df.columns:
            df["ex_dividend_date"] = pd.to_datetime(df["ex_dividend_date"])
        self._div_df = df
        return df

    def _historical_before(self, as_of: date) -> pd.DataFrame:
        """Get dividend records available on or before as_of date."""
        df = self._load_dividends()
        return df[df["ex_dividend_date"].dt.date <= as_of].copy()

    def _trailing_annual_dividend(self, as_of: date) -> float:
        """Sum of dividends in the trailing 4 quarters (approximately 1 year)."""
        hist = self._historical_before(as_of)
        one_year_ago = as_of - timedelta(days=365)
        recent = hist[hist["ex_dividend_date"].dt.date > one_year_ago]
        return recent["amount"].sum()

    def _quarterly_seasonality(self, as_of: date) -> dict[int, float]:
        """
        Compute quarterly seasonality weights from last 3 years of data.
        Returns {quarter: weight} where weights sum to 1.0.
        """
        hist = self._historical_before(as_of)
        three_years_ago = as_of - timedelta(days=3 * 365)
        recent = hist[hist["ex_dividend_date"].dt.date > three_years_ago].copy()

        if recent.empty:
            return {1: 0.25, 2: 0.25, 3: 0.25, 4: 0.25}

        recent["quarter"] = recent["ex_dividend_date"].dt.quarter
        quarterly_totals = recent.groupby("quarter")["amount"].sum()
        total = quarterly_totals.sum()

        if total == 0:
            return {1: 0.25, 2: 0.25, 3: 0.25, 4: 0.25}

        weights = {}
        for q in range(1, 5):
            weights[q] = quarterly_totals.get(q, 0) / total
        return weights

    def _typical_ex_dates_for_quarter(self, year: int, quarter: int, as_of: date) -> list[date]:
        """
        Estimate ex-dividend date for a quarter based on historical patterns.
        SPY typically pays dividends in mid-month of the third month of each quarter.
        """
        hist = self._historical_before(as_of)
        hist_q = hist[hist["ex_dividend_date"].dt.quarter == quarter].copy()

        if not hist_q.empty:
            typical_day = int(hist_q["ex_dividend_date"].dt.day.median())
        else:
            typical_day = 20

        month = quarter * 3
        try:
            ex = date(year, month, min(typical_day, 28))
        except ValueError:
            ex = date(year, month, 28)
        return [ex]

    def get_expected_dividends(
        self, from_date: date, to_date: date, as_of: date | None = None
    ) -> list[DividendEvent]:
        """
        Predict dividend events between from_date and to_date.

        Args:
            from_date: Start of prediction window.
            to_date: End of prediction window.
            as_of: Information cutoff date for avoiding look-ahead bias.
                   Defaults to from_date.
        """
        if as_of is None:
            as_of = from_date

        trailing = self._trailing_annual_dividend(as_of)
        projected_annual = trailing * (1 + self._growth_rate)
        seasonality = self._quarterly_seasonality(as_of)

        events = []
        current = date(from_date.year, ((from_date.month - 1) // 3) * 3 + 1, 1)
        end_boundary = to_date + timedelta(days=92)

        while current < end_boundary:
            quarter = (current.month - 1) // 3 + 1
            year = current.year
            ex_dates = self._typical_ex_dates_for_quarter(year, quarter, as_of)

            quarterly_amount = projected_annual * seasonality.get(quarter, 0.25)
            per_payment = quarterly_amount / max(len(ex_dates), 1)

            for ex in ex_dates:
                if from_date <= ex <= to_date:
                    events.append(DividendEvent(ex_date=ex, amount=per_payment))

            if current.month + 3 > 12:
                current = date(current.year + 1, (current.month + 3) - 12, 1)
            else:
                current = date(current.year, current.month + 3, 1)

        return events

    def get_cumulative_dividends(
        self, from_date: date, to_date: date, as_of: date | None = None
    ) -> float:
        """Total expected dividends between two dates."""
        events = self.get_expected_dividends(from_date, to_date, as_of)
        return sum(e.amount for e in events)

    def get_actual_dividends(
        self, from_date: date, to_date: date
    ) -> list[DividendEvent]:
        """Get actual historical dividend events (for backtest verification)."""
        df = self._load_dividends()
        mask = (
            (df["ex_dividend_date"].dt.date >= from_date)
            & (df["ex_dividend_date"].dt.date <= to_date)
        )
        subset = df[mask]
        return [
            DividendEvent(ex_date=row["ex_dividend_date"].date(), amount=row["amount"])
            for _, row in subset.iterrows()
        ]
