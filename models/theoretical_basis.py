from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from data.dividends import DividendEvent


@dataclass(frozen=True)
class BasisResult:
    timestamp: date
    spy_price: float
    es_price: float
    s_index: float
    f_theory: float
    theoretical_basis: float
    actual_basis: float
    mispricing: float
    sofr_rate: float
    days_to_expiry: int
    carry_cost: float
    div_value: float


class TheoreticalBasis:
    """
    Calculate theoretical futures price and basis.

    F_theory = S_index * (1 + r * T) - D_pv

    Where:
    - S_index = SPY_price * 10 (convert to index points)
    - r = SOFR rate (annualized, decimal)
    - T = days_to_expiry / 365
    - D_pv = sum of expected dividends * 10 (converted to index points)
    """

    def calculate(
        self,
        spy_price: float,
        es_price: float,
        sofr_rate: float,
        days_to_expiry: int,
        expected_dividends: list[DividendEvent] | None = None,
        as_of_date: date | None = None,
    ) -> BasisResult:
        s_index = spy_price * 10
        t = days_to_expiry / 365.0
        carry_cost = s_index * sofr_rate * t

        div_value = 0.0
        if expected_dividends:
            div_value = sum(d.amount * 10 for d in expected_dividends)

        f_theory = s_index + carry_cost - div_value
        theoretical_basis = f_theory - s_index  # = carry_cost - div_value
        actual_basis = es_price - s_index
        mispricing = actual_basis - theoretical_basis

        return BasisResult(
            timestamp=as_of_date or date.today(),
            spy_price=spy_price,
            es_price=es_price,
            s_index=s_index,
            f_theory=f_theory,
            theoretical_basis=theoretical_basis,
            actual_basis=actual_basis,
            mispricing=mispricing,
            sofr_rate=sofr_rate,
            days_to_expiry=days_to_expiry,
            carry_cost=carry_cost,
            div_value=div_value,
        )

    def calculate_simple(
        self,
        spy_price: float,
        es_price: float,
        as_of_date: date | None = None,
    ) -> BasisResult:
        """
        Simplified calculation without carry cost or dividends.
        Useful for Phase 1 quick validation of mean-reversion in raw basis.
        """
        s_index = spy_price * 10
        actual_basis = es_price - s_index

        return BasisResult(
            timestamp=as_of_date or date.today(),
            spy_price=spy_price,
            es_price=es_price,
            s_index=s_index,
            f_theory=s_index,
            theoretical_basis=0.0,
            actual_basis=actual_basis,
            mispricing=actual_basis,
            sofr_rate=0.0,
            days_to_expiry=0,
            carry_cost=0.0,
            div_value=0.0,
        )
