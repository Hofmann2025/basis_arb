"""Tests for backtest/position.py - P&L calculation correctness."""
from __future__ import annotations

from datetime import date

import pytest

from models.signals import Direction
from backtest.position import PositionManager


@pytest.fixture
def mgr():
    return PositionManager(point_value=50)


class TestOpenClose:
    def test_open_creates_position(self, mgr):
        mgr.open_position(
            timestamp=date(2025, 1, 10),
            direction=Direction.SHORT_ES_LONG_SPY,
            n_contracts=2,
            n_spy_shares=1000,
            es_price=6000.0,
            spy_price=600.0,
            cost=30.0,
            z_score=2.0,
            reason="test",
        )
        assert mgr.has_position
        assert mgr.position_direction == Direction.SHORT_ES_LONG_SPY
        assert mgr.current_position.n_contracts == 2

    def test_cannot_open_twice(self, mgr):
        mgr.open_position(
            timestamp=date(2025, 1, 10),
            direction=Direction.SHORT_ES_LONG_SPY,
            n_contracts=1,
            n_spy_shares=500,
            es_price=6000.0,
            spy_price=600.0,
            cost=15.0,
            z_score=2.0,
            reason="test",
        )
        with pytest.raises(RuntimeError, match="Cannot open"):
            mgr.open_position(
                timestamp=date(2025, 1, 11),
                direction=Direction.LONG_ES_SHORT_SPY,
                n_contracts=1,
                n_spy_shares=500,
                es_price=6000.0,
                spy_price=600.0,
                cost=15.0,
                z_score=-2.0,
                reason="test2",
            )

    def test_cannot_close_without_position(self, mgr):
        with pytest.raises(RuntimeError, match="No position"):
            mgr.close_position(
                timestamp=date(2025, 1, 15),
                es_price=6010.0,
                spy_price=601.0,
                cost=15.0,
                z_score=0.1,
                reason="test",
            )

    def test_close_clears_position(self, mgr):
        mgr.open_position(
            timestamp=date(2025, 1, 10),
            direction=Direction.SHORT_ES_LONG_SPY,
            n_contracts=1,
            n_spy_shares=500,
            es_price=6000.0,
            spy_price=600.0,
            cost=15.0,
            z_score=2.0,
            reason="test",
        )
        mgr.close_position(
            timestamp=date(2025, 1, 20),
            es_price=5990.0,
            spy_price=599.0,
            cost=15.0,
            z_score=0.1,
            reason="exit",
        )
        assert not mgr.has_position
        assert mgr.position_direction == Direction.FLAT


class TestPnLCalculation:
    def test_short_es_long_spy_profitable(self, mgr):
        """
        Short ES at 6000, ES drops to 5980 -> ES profit.
        Long SPY at 600, SPY drops to 598 -> SPY loss.
        Net should be positive (futures converges).

        ES P&L = (5980 - 6000) * 50 * 2 * (-1) = +2000
        SPY P&L = (598 - 600) * 1000 * (+1) = -2000
        So hedged P&L ~0 from directional, but the mispricing
        capturing is what generates profit.

        Let's construct a scenario where the basis narrows:
        Open:  ES=6020, SPY=600 (basis=6020-6000=20, futures rich)
        Close: ES=6005, SPY=600 (basis=6005-6000=5, basis narrowed)
        """
        mgr.open_position(
            timestamp=date(2025, 1, 10),
            direction=Direction.SHORT_ES_LONG_SPY,
            n_contracts=2,
            n_spy_shares=1000,
            es_price=6020.0,
            spy_price=600.0,
            cost=30.0,
            z_score=2.0,
            reason="open",
        )
        _, summary = mgr.close_position(
            timestamp=date(2025, 1, 20),
            es_price=6005.0,
            spy_price=600.0,
            cost=30.0,
            z_score=0.1,
            reason="close",
        )

        # ES P&L = (6005 - 6020) * 50 * 2 * (-1) = 15 * 50 * 2 = +1500
        assert summary["es_pnl"] == pytest.approx(1500.0)
        # SPY P&L = (600 - 600) * 1000 * (+1) = 0
        assert summary["spy_pnl"] == pytest.approx(0.0)
        # gross = 1500 + 0 + 0 dividends = 1500
        assert summary["gross_pnl"] == pytest.approx(1500.0)
        # cost = 30 open + 30 close + 0 borrow = 60
        assert summary["trade_cost"] == pytest.approx(60.0)
        # net = 1500 - 60 = 1440
        assert summary["net_pnl"] == pytest.approx(1440.0)

    def test_long_es_short_spy_profitable(self, mgr):
        """
        Futures cheap scenario: basis widens back to fair.
        Open:  ES=5980, SPY=600 (basis=-20, futures cheap)
        Close: ES=5998, SPY=600 (basis=-2, reverted)
        """
        mgr.open_position(
            timestamp=date(2025, 1, 10),
            direction=Direction.LONG_ES_SHORT_SPY,
            n_contracts=2,
            n_spy_shares=1000,
            es_price=5980.0,
            spy_price=600.0,
            cost=30.0,
            z_score=-2.0,
            reason="open",
        )
        _, summary = mgr.close_position(
            timestamp=date(2025, 1, 20),
            es_price=5998.0,
            spy_price=600.0,
            cost=30.0,
            z_score=-0.1,
            reason="close",
        )

        # ES P&L = (5998 - 5980) * 50 * 2 * (+1) = +1800
        assert summary["es_pnl"] == pytest.approx(1800.0)
        # SPY P&L = (600 - 600) * 1000 * (-1) = 0
        assert summary["spy_pnl"] == pytest.approx(0.0)
        assert summary["net_pnl"] == pytest.approx(1800.0 - 60.0)

    def test_losing_trade(self, mgr):
        """Basis moves against us."""
        mgr.open_position(
            timestamp=date(2025, 1, 10),
            direction=Direction.SHORT_ES_LONG_SPY,
            n_contracts=1,
            n_spy_shares=500,
            es_price=6010.0,
            spy_price=600.0,
            cost=15.0,
            z_score=1.8,
            reason="open",
        )
        _, summary = mgr.close_position(
            timestamp=date(2025, 1, 20),
            es_price=6030.0,  # ES went UP, bad for short ES
            spy_price=600.0,
            cost=15.0,
            z_score=2.5,
            reason="max_hold",
        )

        # ES P&L = (6030 - 6010) * 50 * 1 * (-1) = -1000
        assert summary["es_pnl"] == pytest.approx(-1000.0)
        assert summary["net_pnl"] < 0

    def test_uses_injected_point_value(self):
        """Point value should come from constructor, not hardcoded."""
        mgr100 = PositionManager(point_value=100)
        mgr100.open_position(
            timestamp=date(2025, 1, 10),
            direction=Direction.SHORT_ES_LONG_SPY,
            n_contracts=1,
            n_spy_shares=500,
            es_price=6020.0,
            spy_price=600.0,
            cost=0.0,
            z_score=2.0,
            reason="test",
        )
        _, summary = mgr100.close_position(
            timestamp=date(2025, 1, 20),
            es_price=6010.0,
            spy_price=600.0,
            cost=0.0,
            z_score=0.1,
            reason="exit",
        )
        # ES P&L = (6010 - 6020) * 100 * 1 * (-1) = +1000
        assert summary["es_pnl"] == pytest.approx(1000.0)


class TestDividendsAndBorrow:
    def test_dividends_short_spy_pays(self, mgr):
        """Direction +1 (long ES, short SPY) -> pays dividends."""
        mgr.open_position(
            timestamp=date(2025, 1, 10),
            direction=Direction.LONG_ES_SHORT_SPY,
            n_contracts=1,
            n_spy_shares=500,
            es_price=6000.0,
            spy_price=600.0,
            cost=15.0,
            z_score=-2.0,
            reason="test",
        )
        # Dividend of $1.50 per share
        mgr.update_daily(6000.0, 600.0, dividend_amount=1.50, borrow_cost=0.0)

        pos = mgr.current_position
        # div_effect = 1.50 * 500 * (-1) = -750 (pays out)
        assert pos.cumulative_dividends == pytest.approx(-750.0)

    def test_dividends_long_spy_receives(self, mgr):
        """Direction -1 (short ES, long SPY) -> receives dividends."""
        mgr.open_position(
            timestamp=date(2025, 1, 10),
            direction=Direction.SHORT_ES_LONG_SPY,
            n_contracts=1,
            n_spy_shares=500,
            es_price=6000.0,
            spy_price=600.0,
            cost=15.0,
            z_score=2.0,
            reason="test",
        )
        mgr.update_daily(6000.0, 600.0, dividend_amount=1.50, borrow_cost=0.0)

        pos = mgr.current_position
        # div_effect = 1.50 * 500 * (+1) = +750 (receives)
        assert pos.cumulative_dividends == pytest.approx(750.0)

    def test_borrow_cost_accumulates(self, mgr):
        mgr.open_position(
            timestamp=date(2025, 1, 10),
            direction=Direction.LONG_ES_SHORT_SPY,
            n_contracts=1,
            n_spy_shares=500,
            es_price=6000.0,
            spy_price=600.0,
            cost=15.0,
            z_score=-2.0,
            reason="test",
        )
        mgr.update_daily(6000.0, 600.0, borrow_cost=10.0)
        mgr.update_daily(6000.0, 600.0, borrow_cost=10.0)

        pos = mgr.current_position
        assert pos.cumulative_borrow_cost == pytest.approx(20.0)
        assert pos.holding_days == 2

    def test_dividends_and_borrow_in_pnl(self, mgr):
        """Verify dividends and borrow costs flow into close_position net_pnl."""
        mgr.open_position(
            timestamp=date(2025, 1, 10),
            direction=Direction.SHORT_ES_LONG_SPY,
            n_contracts=1,
            n_spy_shares=500,
            es_price=6000.0,
            spy_price=600.0,
            cost=15.0,
            z_score=2.0,
            reason="test",
        )
        mgr.update_daily(6000.0, 600.0, dividend_amount=1.50, borrow_cost=0.0)

        _, summary = mgr.close_position(
            timestamp=date(2025, 1, 15),
            es_price=6000.0,
            spy_price=600.0,
            cost=15.0,
            z_score=0.1,
            reason="exit",
        )
        # No price movement. Dividends = +750. Costs = 15+15 = 30.
        assert summary["dividends"] == pytest.approx(750.0)
        assert summary["gross_pnl"] == pytest.approx(750.0)
        assert summary["net_pnl"] == pytest.approx(750.0 - 30.0)


class TestHoldingDays:
    def test_holding_days_increment(self, mgr):
        mgr.open_position(
            timestamp=date(2025, 1, 10),
            direction=Direction.SHORT_ES_LONG_SPY,
            n_contracts=1,
            n_spy_shares=500,
            es_price=6000.0,
            spy_price=600.0,
            cost=15.0,
            z_score=2.0,
            reason="test",
        )
        assert mgr.holding_days == 0
        mgr.update_daily(6000.0, 600.0)
        assert mgr.holding_days == 1
        mgr.update_daily(6000.0, 600.0)
        assert mgr.holding_days == 2

    def test_no_position_returns_zero(self, mgr):
        assert mgr.holding_days == 0
