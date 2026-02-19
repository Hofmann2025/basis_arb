"""Tests for models/theoretical_basis.py - cost-of-carry pricing formula."""
from __future__ import annotations

from datetime import date

import pytest

from data.dividends import DividendEvent
from models.theoretical_basis import TheoreticalBasis


@pytest.fixture
def model():
    return TheoreticalBasis()


class TestTheoreticalBasisCalculate:
    def test_no_dividends_no_rate(self, model):
        """With zero rate and no dividends, F_theory should equal S_index."""
        result = model.calculate(
            spy_price=600.0,
            es_price=6010.0,
            sofr_rate=0.0,
            days_to_expiry=90,
            expected_dividends=[],
            as_of_date=date(2025, 1, 1),
        )
        assert result.s_index == pytest.approx(6000.0)
        assert result.f_theory == pytest.approx(6000.0)
        assert result.theoretical_basis == pytest.approx(0.0)
        assert result.actual_basis == pytest.approx(10.0)
        assert result.mispricing == pytest.approx(10.0)

    def test_carry_cost_increases_theoretical_price(self, model):
        """Positive rate should make F_theory > S_index."""
        result = model.calculate(
            spy_price=600.0,
            es_price=6000.0,
            sofr_rate=0.05,
            days_to_expiry=90,
            expected_dividends=[],
            as_of_date=date(2025, 1, 1),
        )
        # carry = 6000 * 0.05 * (90/365) = 73.97...
        expected_carry = 6000.0 * 0.05 * (90 / 365)
        assert result.carry_cost == pytest.approx(expected_carry, rel=1e-6)
        assert result.f_theory == pytest.approx(6000.0 + expected_carry, rel=1e-6)
        assert result.theoretical_basis == pytest.approx(expected_carry, rel=1e-6)

    def test_dividends_reduce_theoretical_price(self, model):
        """Dividends should lower F_theory."""
        divs = [
            DividendEvent(ex_date=date(2025, 2, 1), amount=1.5),
            DividendEvent(ex_date=date(2025, 3, 1), amount=1.5),
        ]
        result = model.calculate(
            spy_price=600.0,
            es_price=6000.0,
            sofr_rate=0.0,
            days_to_expiry=90,
            expected_dividends=divs,
            as_of_date=date(2025, 1, 1),
        )
        # div_value = (1.5 + 1.5) * 10 = 30.0 index points
        assert result.div_value == pytest.approx(30.0)
        assert result.f_theory == pytest.approx(6000.0 - 30.0)
        assert result.theoretical_basis == pytest.approx(-30.0)

    def test_mispricing_positive_when_futures_rich(self, model):
        """ES trading above theoretical -> positive mispricing."""
        result = model.calculate(
            spy_price=600.0,
            es_price=6100.0,  # well above fair value
            sofr_rate=0.04,
            days_to_expiry=90,
            expected_dividends=[],
            as_of_date=date(2025, 1, 1),
        )
        assert result.mispricing > 0

    def test_mispricing_negative_when_futures_cheap(self, model):
        """ES trading below theoretical -> negative mispricing."""
        result = model.calculate(
            spy_price=600.0,
            es_price=5900.0,  # below fair value
            sofr_rate=0.04,
            days_to_expiry=90,
            expected_dividends=[],
            as_of_date=date(2025, 1, 1),
        )
        assert result.mispricing < 0

    def test_hand_calculated_example(self, model):
        """Full hand-calculated verification."""
        # SPY=600, ES=6080, SOFR=5%, 90 days, div=1.5 per share
        divs = [DividendEvent(ex_date=date(2025, 2, 15), amount=1.5)]
        result = model.calculate(
            spy_price=600.0,
            es_price=6080.0,
            sofr_rate=0.05,
            days_to_expiry=90,
            expected_dividends=divs,
            as_of_date=date(2025, 1, 1),
        )
        s_index = 6000.0
        carry = 6000.0 * 0.05 * (90 / 365)  # ~73.97
        div_val = 1.5 * 10  # 15.0
        f_theory = s_index + carry - div_val  # ~6058.97
        theo_basis = carry - div_val  # ~58.97
        actual_basis = 6080.0 - 6000.0  # 80.0
        mispricing = actual_basis - theo_basis  # ~21.03

        assert result.f_theory == pytest.approx(f_theory, rel=1e-6)
        assert result.mispricing == pytest.approx(mispricing, rel=1e-6)


class TestSimpleBasis:
    def test_simple_returns_raw_basis(self, model):
        result = model.calculate_simple(
            spy_price=600.0, es_price=6010.0, as_of_date=date(2025, 1, 1)
        )
        assert result.s_index == pytest.approx(6000.0)
        assert result.actual_basis == pytest.approx(10.0)
        assert result.mispricing == pytest.approx(10.0)
        assert result.theoretical_basis == pytest.approx(0.0)
        assert result.carry_cost == pytest.approx(0.0)
        assert result.div_value == pytest.approx(0.0)
