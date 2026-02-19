"""Tests for backtest/costs.py - transaction cost model."""
from __future__ import annotations

import pytest

from backtest.costs import CostModel


@pytest.fixture
def cost_model():
    return CostModel()


class TestTradeCost:
    def test_single_contract_normal_vix(self, cost_model):
        result = cost_model.calculate_trade_cost(
            n_contracts=1, n_spy_shares=500, vix=20
        )
        # ES: commission=2.50, spread=0.25*50=12.50 -> 15.00
        # SPY: 500*0.01 = 5.00
        assert result.es_commission == pytest.approx(2.50)
        assert result.es_spread_cost == pytest.approx(12.50)
        assert result.spy_spread_cost == pytest.approx(5.00)
        assert result.total == pytest.approx(20.00)

    def test_multiple_contracts(self, cost_model):
        result = cost_model.calculate_trade_cost(
            n_contracts=3, n_spy_shares=1500, vix=None
        )
        assert result.es_commission == pytest.approx(7.50)
        assert result.es_spread_cost == pytest.approx(37.50)
        assert result.spy_spread_cost == pytest.approx(15.00)
        assert result.total == pytest.approx(60.00)

    def test_high_vix_doubles_spread_costs(self, cost_model):
        normal = cost_model.calculate_trade_cost(
            n_contracts=1, n_spy_shares=500, vix=20
        )
        high_vix = cost_model.calculate_trade_cost(
            n_contracts=1, n_spy_shares=500, vix=35
        )
        # Commission stays same, spread costs double
        assert high_vix.es_commission == normal.es_commission
        assert high_vix.es_spread_cost == pytest.approx(normal.es_spread_cost * 2)
        assert high_vix.spy_spread_cost == pytest.approx(normal.spy_spread_cost * 2)

    def test_no_vix_uses_normal_multiplier(self, cost_model):
        result = cost_model.calculate_trade_cost(
            n_contracts=1, n_spy_shares=500, vix=None
        )
        assert result.es_spread_cost == pytest.approx(12.50)


class TestBorrowCost:
    def test_basic_borrow_cost(self, cost_model):
        result = cost_model.calculate_borrow_cost(
            n_spy_shares=1000, spy_price=600.0, holding_days=30
        )
        # short_value = 1000 * 600 = 600,000
        # daily = 600,000 * 0.003 / 365 = 4.931...
        # total = 4.931 * 30 = 147.945...
        assert result.daily_cost == pytest.approx(600_000 * 0.003 / 365, rel=1e-6)
        assert result.total_cost == pytest.approx(result.daily_cost * 30)
        assert result.holding_days == 30

    def test_custom_borrow_rate(self, cost_model):
        result = cost_model.calculate_borrow_cost(
            n_spy_shares=1000, spy_price=600.0, holding_days=1, annual_rate=0.01
        )
        assert result.daily_cost == pytest.approx(600_000 * 0.01 / 365, rel=1e-6)

    def test_daily_borrow_cost(self, cost_model):
        daily = cost_model.calculate_daily_borrow_cost(
            n_spy_shares=500, spy_price=600.0
        )
        assert daily == pytest.approx(500 * 600 * 0.003 / 365, rel=1e-6)


class TestSpreadTradeCost:
    def test_single_pair(self, cost_model):
        cost = cost_model.calculate_spread_trade_cost(n_pairs=1, vix=20)
        # 1 pair = 2 contracts: commission = 2*2.50 = 5.00
        # spread = 2 * 0.25 * 50 = 25.00
        assert cost == pytest.approx(30.00)

    def test_high_vix(self, cost_model):
        normal = cost_model.calculate_spread_trade_cost(n_pairs=1, vix=20)
        high = cost_model.calculate_spread_trade_cost(n_pairs=1, vix=35)
        # Spread doubles, commission stays
        assert high > normal
