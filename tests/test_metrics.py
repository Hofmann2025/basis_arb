"""Tests for backtest/metrics.py - performance calculations."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtest.metrics import PerformanceMetrics


@pytest.fixture
def calc():
    return PerformanceMetrics(risk_free_rate=0.0)


class TestBasicMetrics:
    def test_empty_returns(self, calc):
        report = calc.calculate(pd.Series(dtype=float), [])
        assert report.total_return == 0.0
        assert report.total_trades == 0

    def test_constant_positive_returns(self, calc):
        # 252 days of 0.1% daily return
        dates = pd.date_range("2025-01-01", periods=252, freq="B")
        returns = pd.Series(0.001, index=dates)
        report = calc.calculate(returns, [])

        assert report.total_return > 0
        assert report.annualized_return > 0
        assert report.annualized_volatility > 0
        assert report.max_drawdown == pytest.approx(0.0)
        assert report.sharpe_ratio > 0

    def test_losing_strategy(self, calc):
        dates = pd.date_range("2025-01-01", periods=100, freq="B")
        returns = pd.Series(-0.002, index=dates)
        report = calc.calculate(returns, [])

        assert report.total_return < 0
        assert report.annualized_return < 0
        assert report.max_drawdown > 0

    def test_total_return_calculation(self, calc):
        dates = pd.date_range("2025-01-01", periods=3, freq="B")
        returns = pd.Series([0.01, 0.02, -0.01], index=dates)
        report = calc.calculate(returns, [])

        expected = (1.01 * 1.02 * 0.99) - 1
        assert report.total_return == pytest.approx(expected, rel=1e-6)


class TestDrawdown:
    def test_drawdown_from_peak(self, calc):
        dates = pd.date_range("2025-01-01", periods=5, freq="B")
        # Go up then down
        returns = pd.Series([0.10, 0.10, -0.15, -0.10, 0.05], index=dates)
        report = calc.calculate(returns, [])
        assert report.max_drawdown > 0
        assert report.max_drawdown < 1.0

    def test_no_drawdown(self, calc):
        dates = pd.date_range("2025-01-01", periods=5, freq="B")
        returns = pd.Series([0.01, 0.01, 0.01, 0.01, 0.01], index=dates)
        report = calc.calculate(returns, [])
        assert report.max_drawdown == pytest.approx(0.0)


class TestTradeStats:
    def test_all_winners(self, calc):
        trades = [
            {"net_pnl": 100, "holding_days": 5},
            {"net_pnl": 200, "holding_days": 10},
        ]
        dates = pd.date_range("2025-01-01", periods=20, freq="B")
        returns = pd.Series(0.001, index=dates)
        report = calc.calculate(returns, trades)

        assert report.total_trades == 2
        assert report.win_rate == pytest.approx(1.0)
        assert report.avg_win == pytest.approx(150.0)
        assert report.profit_factor == float("inf")
        assert report.avg_holding_days == pytest.approx(7.5)

    def test_mixed_trades(self, calc):
        trades = [
            {"net_pnl": 300, "holding_days": 5},
            {"net_pnl": -100, "holding_days": 10},
            {"net_pnl": 200, "holding_days": 7},
        ]
        dates = pd.date_range("2025-01-01", periods=30, freq="B")
        returns = pd.Series(0.001, index=dates)
        report = calc.calculate(returns, trades)

        assert report.total_trades == 3
        assert report.win_rate == pytest.approx(2 / 3)
        assert report.avg_win == pytest.approx(250.0)
        assert report.avg_loss == pytest.approx(-100.0)
        # profit_factor = 500 / 100 = 5.0
        assert report.profit_factor == pytest.approx(5.0)

    def test_no_trades(self, calc):
        dates = pd.date_range("2025-01-01", periods=10, freq="B")
        returns = pd.Series(0.0, index=dates)
        report = calc.calculate(returns, [])
        assert report.total_trades == 0
        assert report.win_rate == 0.0


class TestYearlyReturns:
    def test_multi_year(self, calc):
        dates = pd.date_range("2024-01-01", "2025-12-31", freq="B")
        returns = pd.Series(0.0004, index=dates)
        report = calc.calculate(returns, [])

        assert 2024 in report.yearly_returns.index
        assert 2025 in report.yearly_returns.index
        assert all(r > 0 for r in report.yearly_returns)
