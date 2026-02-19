from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from config import get_config
from data.dividends import DividendPredictor


@dataclass(frozen=True)
class SpreadResult:
    timestamp: date
    near_price: float
    far_price: float
    actual_spread: float
    theoretical_spread: float
    spread_mispricing: float
    in_roll_window: bool


@dataclass(frozen=True)
class SpreadSignal:
    timestamp: date
    direction: int  # +1 = buy spread (buy far, sell near), -1 = sell spread
    z_score: float
    spread_mispricing: float
    in_roll_window: bool
    reason: str


class CalendarSpreadModel:
    """
    Near-month vs Far-month calendar spread arbitrage.

    Theoretical spread:
        Spread_theory = S * r * dT - (D_far - D_near)
    where dT = (far_expiry - near_expiry) / 365

    Signals based on z-score of spread mispricing.
    Uses tighter thresholds during roll window (last 10 days before near expiry).
    """

    def __init__(self):
        cfg_cs = "calendar_spread"
        self._lookback = get_config(f"{cfg_cs}.lookback_window", 20)
        self._entry_z = get_config(f"{cfg_cs}.entry_threshold", 1.5)
        self._exit_z = get_config(f"{cfg_cs}.exit_threshold", 0.3)
        self._max_hold = get_config("basis_arb.max_hold_days", 60)
        self._roll_window_days = get_config(f"{cfg_cs}.roll_window_days", 10)
        self._roll_entry_z = get_config(f"{cfg_cs}.roll_window_entry_threshold", 1.0)
        self._div_predictor = DividendPredictor()

    def calculate_spread(
        self,
        spy_price: float,
        near_price: float,
        far_price: float,
        sofr_rate: float,
        near_expiry: date,
        far_expiry: date,
        current_date: date,
    ) -> SpreadResult:
        s_index = spy_price * 10
        delta_t = (far_expiry - near_expiry).days / 365.0
        days_to_near = (near_expiry - current_date).days
        in_roll = days_to_near <= self._roll_window_days

        carry_spread = s_index * sofr_rate * delta_t

        d_near = self._div_predictor.get_cumulative_dividends(
            current_date, near_expiry, as_of=current_date
        ) * 10
        d_far = self._div_predictor.get_cumulative_dividends(
            current_date, far_expiry, as_of=current_date
        ) * 10
        div_diff = d_far - d_near

        theoretical = carry_spread - div_diff
        actual = far_price - near_price
        mispricing = actual - theoretical

        return SpreadResult(
            timestamp=current_date,
            near_price=near_price,
            far_price=far_price,
            actual_spread=actual,
            theoretical_spread=theoretical,
            spread_mispricing=mispricing,
            in_roll_window=in_roll,
        )

    def compute_z_scores(self, mispricing_series: pd.Series) -> pd.Series:
        rolling_mean = mispricing_series.rolling(
            window=self._lookback, min_periods=self._lookback
        ).mean()
        rolling_std = mispricing_series.rolling(
            window=self._lookback, min_periods=self._lookback
        ).std()
        return (mispricing_series - rolling_mean) / rolling_std

    def generate_signal(
        self,
        z_score: float,
        spread_mispricing: float,
        current_date: date,
        in_roll_window: bool,
        has_position: bool,
        position_direction: int,
        holding_days: int,
    ) -> SpreadSignal:
        if np.isnan(z_score):
            return SpreadSignal(
                timestamp=current_date,
                direction=0,
                z_score=float("nan"),
                spread_mispricing=spread_mispricing,
                in_roll_window=in_roll_window,
                reason="insufficient_data",
            )

        entry_z = self._roll_entry_z if in_roll_window else self._entry_z

        if has_position:
            should_exit = abs(z_score) < self._exit_z or holding_days >= self._max_hold

            if should_exit:
                reason = (
                    f"mean_reversion z={z_score:.2f}"
                    if abs(z_score) < self._exit_z
                    else f"max_hold days={holding_days}"
                )
                return SpreadSignal(
                    timestamp=current_date,
                    direction=0,
                    z_score=z_score,
                    spread_mispricing=spread_mispricing,
                    in_roll_window=in_roll_window,
                    reason=reason,
                )

            return SpreadSignal(
                timestamp=current_date,
                direction=position_direction,
                z_score=z_score,
                spread_mispricing=spread_mispricing,
                in_roll_window=in_roll_window,
                reason="hold",
            )

        if z_score > entry_z:
            return SpreadSignal(
                timestamp=current_date,
                direction=-1,
                z_score=z_score,
                spread_mispricing=spread_mispricing,
                in_roll_window=in_roll_window,
                reason=f"spread_rich z={z_score:.2f}",
            )

        if z_score < -entry_z:
            return SpreadSignal(
                timestamp=current_date,
                direction=1,
                z_score=z_score,
                spread_mispricing=spread_mispricing,
                in_roll_window=in_roll_window,
                reason=f"spread_cheap z={z_score:.2f}",
            )

        return SpreadSignal(
            timestamp=current_date,
            direction=0,
            z_score=z_score,
            spread_mispricing=spread_mispricing,
            in_roll_window=in_roll_window,
            reason="no_signal",
        )
