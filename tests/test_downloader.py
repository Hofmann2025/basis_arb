"""Tests for data/downloader.py - contract code parsing and expiry dates."""
from __future__ import annotations

from datetime import date

import pytest

from data.downloader import (
    get_expiry_date,
    generate_contract_codes,
    get_active_contracts,
    _third_friday,
)


class TestThirdFriday:
    def test_march_2025(self):
        # March 2025: 1st is Saturday -> first Friday is Mar 7 -> third Friday is Mar 21
        assert _third_friday(2025, 3) == date(2025, 3, 21)

    def test_june_2025(self):
        # June 2025: 1st is Sunday -> first Friday is Jun 6 -> third Friday is Jun 20
        assert _third_friday(2025, 6) == date(2025, 6, 20)

    def test_september_2025(self):
        # Sep 2025: 1st is Monday -> first Friday is Sep 5 -> third Friday is Sep 19
        assert _third_friday(2025, 9) == date(2025, 9, 19)

    def test_december_2025(self):
        # Dec 2025: 1st is Monday -> first Friday is Dec 5 -> third Friday is Dec 19
        assert _third_friday(2025, 12) == date(2025, 12, 19)

    def test_month_starting_on_friday(self):
        # May 2026: 1st is Friday -> first Friday is May 1 -> third Friday is May 15
        assert _third_friday(2026, 5) == date(2026, 5, 15)


class TestGetExpiryDate:
    def test_basic_h_code(self):
        assert get_expiry_date("ESH2025") == _third_friday(2025, 3)

    def test_basic_m_code(self):
        assert get_expiry_date("ESM2025") == _third_friday(2025, 6)

    def test_basic_u_code(self):
        assert get_expiry_date("ESU2025") == _third_friday(2025, 9)

    def test_basic_z_code(self):
        assert get_expiry_date("ESZ2025") == _third_friday(2025, 12)

    def test_with_prefix(self):
        assert get_expiry_date("I:ESH2025") == _third_friday(2025, 3)

    def test_lowercase(self):
        assert get_expiry_date("esh2025") == _third_friday(2025, 3)

    def test_invalid_month_code(self):
        with pytest.raises(ValueError, match="Unknown month code"):
            get_expiry_date("ESA2025")


class TestGenerateContractCodes:
    def test_single_year(self):
        contracts = generate_contract_codes(2025, 2025)
        assert len(contracts) == 4
        tickers = [c["ticker"] for c in contracts]
        assert tickers == ["ESH2025", "ESM2025", "ESU2025", "ESZ2025"]

    def test_multi_year(self):
        contracts = generate_contract_codes(2024, 2025)
        assert len(contracts) == 8

    def test_contract_metadata(self):
        contracts = generate_contract_codes(2025, 2025)
        h = contracts[0]
        assert h["ticker"] == "ESH2025"
        assert h["polygon_ticker"] == "I:ESH2025"
        assert h["month_code"] == "H"
        assert h["month"] == 3
        assert h["year"] == 2025
        assert h["expiry_date"] == _third_friday(2025, 3)


class TestGetActiveContracts:
    def test_returns_future_contracts(self):
        active = get_active_contracts(date(2025, 1, 1), n_contracts=3)
        assert len(active) == 3
        assert active[0]["month_code"] == "H"
        assert active[0]["year"] == 2025

    def test_after_march_expiry(self):
        active = get_active_contracts(date(2025, 3, 22), n_contracts=2)
        assert active[0]["ticker"] == "ESM2025"

    def test_respects_n_contracts(self):
        active = get_active_contracts(date(2025, 1, 1), n_contracts=1)
        assert len(active) == 1

    def test_contracts_sorted_by_expiry(self):
        active = get_active_contracts(date(2025, 1, 1), n_contracts=3)
        for i in range(len(active) - 1):
            assert active[i]["expiry_date"] < active[i + 1]["expiry_date"]
