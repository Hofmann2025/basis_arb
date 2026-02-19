from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import IntEnum

import numpy as np
import pandas as pd

from config import get_config


class Direction(IntEnum):
    LONG_ES_SHORT_SPY = 1   # futures cheap -> buy ES, sell SPY
    SHORT_ES_LONG_SPY = -1  # futures rich  -> sell ES, buy SPY
    FLAT = 0


@dataclass(frozen=True)
class Signal:
    timestamp: date
    direction: Direction
    z_score: float
    mispricing: float
    reason: str


@dataclass(frozen=True)
class PositionSizing:
    n_contracts: int
    n_spy_shares: int
    notional_es: float
    notional_spy: float


class BasisSignal:
    """
    Generate trading signals from mispricing z-scores.

    Entry: |z| > entry_threshold
    Exit:  |z| < exit_threshold OR max_hold_days exceeded OR near expiry
    """

    def __init__(
        self,
        lookback_window: int | None = None,
        entry_threshold: float | None = None,
        exit_threshold: float | None = None,
        max_hold_days: int | None = None,
        days_before_expiry_close: int | None = None,
    ):
        self._lookback = (
            lookback_window if lookback_window is not None
            else get_config("basis_arb.lookback_window", 20)
        )
        self._entry_z = (
            entry_threshold if entry_threshold is not None
            else get_config("basis_arb.entry_threshold", 1.5)
        )
        self._exit_z = (
            exit_threshold if exit_threshold is not None
            else get_config("basis_arb.exit_threshold", 0.3)
        )
        self._max_hold = (
            max_hold_days if max_hold_days is not None
            else get_config("basis_arb.max_hold_days", 60)
        )
        self._expiry_buffer = (
            days_before_expiry_close if days_before_expiry_close is not None
            else get_config("basis_arb.days_before_expiry_close", 5)
        )

    def compute_z_scores(self, mispricing_series: pd.Series) -> pd.Series:
        """
        Compute rolling z-score of mispricing.
        Requires at least lookback_window observations.
        """
        rolling_mean = mispricing_series.rolling(
            window=self._lookback, min_periods=self._lookback
        ).mean()
        rolling_std = mispricing_series.rolling(
            window=self._lookback, min_periods=self._lookback
        ).std()

        rolling_std = rolling_std.replace(0, np.nan)
        z_scores = (mispricing_series - rolling_mean) / rolling_std
        return z_scores

    def compute_current_z(self, mispricing_series: pd.Series) -> float:
        """
        Compute z-score for the latest observation only (O(1) per call).
        Use this in the backtest loop instead of recomputing all z-scores.
        """
        if len(mispricing_series) < self._lookback:
            return float("nan")
        window = mispricing_series.iloc[-self._lookback:]
        mean = window.mean()
        std = window.std()
        if std == 0 or np.isnan(std):
            return float("nan")
        return float((mispricing_series.iloc[-1] - mean) / std)

    def generate_signal(
        self,
        current_z: float,
        mispricing: float,
        current_date: date,
        days_to_expiry: int,
        has_position: bool,
        position_direction: Direction,
        holding_days: int,
    ) -> Signal:
        """Generate a single signal for the current bar."""
        if np.isnan(current_z):
            return Signal(
                timestamp=current_date,
                direction=Direction.FLAT,
                z_score=float("nan"),
                mispricing=mispricing,
                reason="insufficient_data",
            )

        near_expiry = days_to_expiry <= self._expiry_buffer

        if has_position:
            should_exit = (
                abs(current_z) < self._exit_z
                or holding_days >= self._max_hold
                or near_expiry
            )

            if should_exit:
                if abs(current_z) < self._exit_z:
                    reason = f"mean_reversion z={current_z:.2f}"
                elif near_expiry:
                    reason = f"near_expiry days={days_to_expiry}"
                else:
                    reason = f"max_hold days={holding_days}"

                return Signal(
                    timestamp=current_date,
                    direction=Direction.FLAT,
                    z_score=current_z,
                    mispricing=mispricing,
                    reason=reason,
                )

            return Signal(
                timestamp=current_date,
                direction=position_direction,
                z_score=current_z,
                mispricing=mispricing,
                reason="hold",
            )

        if near_expiry:
            return Signal(
                timestamp=current_date,
                direction=Direction.FLAT,
                z_score=current_z,
                mispricing=mispricing,
                reason="no_entry_near_expiry",
            )

        if current_z > self._entry_z:
            return Signal(
                timestamp=current_date,
                direction=Direction.SHORT_ES_LONG_SPY,
                z_score=current_z,
                mispricing=mispricing,
                reason=f"futures_rich z={current_z:.2f}",
            )

        if current_z < -self._entry_z:
            return Signal(
                timestamp=current_date,
                direction=Direction.LONG_ES_SHORT_SPY,
                z_score=current_z,
                mispricing=mispricing,
                reason=f"futures_cheap z={current_z:.2f}",
            )

        return Signal(
            timestamp=current_date,
            direction=Direction.FLAT,
            z_score=current_z,
            mispricing=mispricing,
            reason="no_signal",
        )

    def compute_position_size(
        self,
        direction: Direction,
        capital: float,
        es_price: float,
        spy_price: float,
        max_contracts: int | None = None,
        trade_pct: float | None = None,
    ) -> PositionSizing:
        """
        Compute number of ES contracts and SPY shares.
        Uses fixed notional value approach.
        """
        max_n = (
            max_contracts if max_contracts is not None
            else get_config("basis_arb.max_contracts", 10)
        )
        pct = (
            trade_pct if trade_pct is not None
            else get_config("risk.max_single_trade_pct", 0.20)
        )
        point_value = get_config("costs.es_point_value", 50)

        trade_capital = capital * pct
        notional_per_contract = es_price * point_value
        n_contracts = int(trade_capital / notional_per_contract)
        n_contracts = max(1, min(n_contracts, max_n))

        actual_notional_es = n_contracts * notional_per_contract
        n_spy_shares = int(actual_notional_es / spy_price)

        return PositionSizing(
            n_contracts=n_contracts,
            n_spy_shares=n_spy_shares,
            notional_es=actual_notional_es,
            notional_spy=n_spy_shares * spy_price,
        )
