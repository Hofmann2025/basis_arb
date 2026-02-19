"""Tests for models/signals.py - z-score and signal generation."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from models.signals import BasisSignal, Direction


@pytest.fixture
def signal_gen():
    return BasisSignal(
        lookback_window=5,
        entry_threshold=1.5,
        exit_threshold=0.3,
        max_hold_days=60,
        days_before_expiry_close=5,
    )


class TestComputeZScores:
    def test_insufficient_data_returns_nan(self, signal_gen):
        series = pd.Series([1.0, 2.0, 3.0])
        z = signal_gen.compute_z_scores(series)
        assert z.isna().all()

    def test_enough_data_returns_values(self, signal_gen):
        series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        z = signal_gen.compute_z_scores(series)
        assert not np.isnan(z.iloc[-1])

    def test_constant_series_returns_nan(self, signal_gen):
        """Zero std should produce NaN, not inf."""
        series = pd.Series([5.0] * 10)
        z = signal_gen.compute_z_scores(series)
        # After the fix, zero-std windows should produce NaN
        assert z.iloc[-1] != float("inf")
        assert z.iloc[-1] != float("-inf")
        assert np.isnan(z.iloc[-1])

    def test_z_score_sign(self, signal_gen):
        """Value above mean should have positive z."""
        series = pd.Series([0.0, 0.0, 0.0, 0.0, 0.0, 10.0])
        z = signal_gen.compute_z_scores(series)
        assert z.iloc[-1] > 0


class TestComputeCurrentZ:
    def test_insufficient_data(self, signal_gen):
        series = pd.Series([1.0, 2.0])
        z = signal_gen.compute_current_z(series)
        assert np.isnan(z)

    def test_consistent_with_full_zscore(self, signal_gen):
        series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 3.0, 2.0, 4.0])
        z_full = signal_gen.compute_z_scores(series)
        z_current = signal_gen.compute_current_z(series)
        assert z_current == pytest.approx(z_full.iloc[-1], rel=1e-6)

    def test_constant_returns_nan(self, signal_gen):
        series = pd.Series([3.0] * 10)
        z = signal_gen.compute_current_z(series)
        assert np.isnan(z)


class TestGenerateSignal:
    def test_nan_z_returns_flat(self, signal_gen):
        signal = signal_gen.generate_signal(
            current_z=float("nan"),
            mispricing=5.0,
            current_date=date(2025, 1, 15),
            days_to_expiry=30,
            has_position=False,
            position_direction=Direction.FLAT,
            holding_days=0,
        )
        assert signal.direction == Direction.FLAT
        assert signal.reason == "insufficient_data"

    def test_positive_z_entry_short_es(self, signal_gen):
        """z > +1.5: futures rich -> short ES, long SPY."""
        signal = signal_gen.generate_signal(
            current_z=2.0,
            mispricing=15.0,
            current_date=date(2025, 1, 15),
            days_to_expiry=30,
            has_position=False,
            position_direction=Direction.FLAT,
            holding_days=0,
        )
        assert signal.direction == Direction.SHORT_ES_LONG_SPY
        assert "futures_rich" in signal.reason

    def test_negative_z_entry_long_es(self, signal_gen):
        """z < -1.5: futures cheap -> long ES, short SPY."""
        signal = signal_gen.generate_signal(
            current_z=-2.0,
            mispricing=-15.0,
            current_date=date(2025, 1, 15),
            days_to_expiry=30,
            has_position=False,
            position_direction=Direction.FLAT,
            holding_days=0,
        )
        assert signal.direction == Direction.LONG_ES_SHORT_SPY
        assert "futures_cheap" in signal.reason

    def test_no_signal_below_threshold(self, signal_gen):
        """z within [-1.5, +1.5]: no entry."""
        signal = signal_gen.generate_signal(
            current_z=0.5,
            mispricing=3.0,
            current_date=date(2025, 1, 15),
            days_to_expiry=30,
            has_position=False,
            position_direction=Direction.FLAT,
            holding_days=0,
        )
        assert signal.direction == Direction.FLAT
        assert signal.reason == "no_signal"

    def test_no_entry_near_expiry(self, signal_gen):
        """Don't open new positions within 5 days of expiry."""
        signal = signal_gen.generate_signal(
            current_z=3.0,
            mispricing=20.0,
            current_date=date(2025, 3, 18),
            days_to_expiry=3,
            has_position=False,
            position_direction=Direction.FLAT,
            holding_days=0,
        )
        assert signal.direction == Direction.FLAT
        assert "no_entry_near_expiry" in signal.reason

    def test_exit_mean_reversion(self, signal_gen):
        """|z| < 0.3 while in position -> exit."""
        signal = signal_gen.generate_signal(
            current_z=0.1,
            mispricing=1.0,
            current_date=date(2025, 2, 15),
            days_to_expiry=30,
            has_position=True,
            position_direction=Direction.SHORT_ES_LONG_SPY,
            holding_days=10,
        )
        assert signal.direction == Direction.FLAT
        assert "mean_reversion" in signal.reason

    def test_exit_max_hold(self, signal_gen):
        """Holding > max_hold_days -> exit."""
        signal = signal_gen.generate_signal(
            current_z=1.0,
            mispricing=8.0,
            current_date=date(2025, 3, 15),
            days_to_expiry=30,
            has_position=True,
            position_direction=Direction.SHORT_ES_LONG_SPY,
            holding_days=60,
        )
        assert signal.direction == Direction.FLAT
        assert "max_hold" in signal.reason

    def test_exit_near_expiry(self, signal_gen):
        """Near expiry while in position -> exit."""
        signal = signal_gen.generate_signal(
            current_z=1.0,
            mispricing=8.0,
            current_date=date(2025, 3, 18),
            days_to_expiry=3,
            has_position=True,
            position_direction=Direction.SHORT_ES_LONG_SPY,
            holding_days=10,
        )
        assert signal.direction == Direction.FLAT
        assert "near_expiry" in signal.reason

    def test_hold_continues(self, signal_gen):
        """z still beyond exit threshold -> hold."""
        signal = signal_gen.generate_signal(
            current_z=1.0,
            mispricing=8.0,
            current_date=date(2025, 2, 15),
            days_to_expiry=30,
            has_position=True,
            position_direction=Direction.SHORT_ES_LONG_SPY,
            holding_days=10,
        )
        assert signal.direction == Direction.SHORT_ES_LONG_SPY
        assert signal.reason == "hold"


class TestPositionSizing:
    def test_basic_sizing(self, signal_gen):
        sizing = signal_gen.compute_position_size(
            direction=Direction.SHORT_ES_LONG_SPY,
            capital=5_000_000,
            es_price=6000.0,
            spy_price=600.0,
            max_contracts=10,
            trade_pct=0.20,
        )
        # trade_capital = 5M * 0.20 = 1M
        # notional_per = 6000 * 50 = 300,000
        # n_contracts = int(1M / 300K) = 3
        assert sizing.n_contracts == 3
        # spy_shares = int(3 * 300000 / 600) = 1500
        assert sizing.n_spy_shares == 1500
        assert sizing.notional_es == pytest.approx(900_000)

    def test_min_one_contract(self, signal_gen):
        """Even with tiny capital, should get at least 1 contract."""
        sizing = signal_gen.compute_position_size(
            direction=Direction.SHORT_ES_LONG_SPY,
            capital=100_000,
            es_price=6000.0,
            spy_price=600.0,
            max_contracts=10,
            trade_pct=0.01,
        )
        assert sizing.n_contracts == 1

    def test_respects_max_contracts(self, signal_gen):
        sizing = signal_gen.compute_position_size(
            direction=Direction.SHORT_ES_LONG_SPY,
            capital=100_000_000,
            es_price=6000.0,
            spy_price=600.0,
            max_contracts=3,
            trade_pct=0.50,
        )
        assert sizing.n_contracts == 3
