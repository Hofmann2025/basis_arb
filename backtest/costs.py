from __future__ import annotations

from dataclasses import dataclass

from config import get_config


@dataclass(frozen=True)
class TradeCost:
    es_commission: float
    es_spread_cost: float
    spy_spread_cost: float
    total: float


@dataclass(frozen=True)
class BorrowCost:
    daily_cost: float
    total_cost: float
    holding_days: int


class CostModel:
    """
    Transaction cost model for ES futures + SPY ETF arbitrage.

    ES: commission + bid-ask spread
    SPY: zero commission + tight bid-ask spread + borrow cost (for shorts)
    """

    def __init__(self):
        self._es_commission = get_config("costs.es_commission_per_contract", 2.50)
        self._es_spread_pts = get_config("costs.es_spread_points", 0.25)
        self._es_point_value = get_config("costs.es_point_value", 50)
        self._spy_spread = get_config("costs.spy_spread_per_share", 0.01)
        self._borrow_rate = get_config("costs.spy_borrow_rate_annual", 0.003)
        self._vix_threshold = get_config("risk.vix_high_threshold", 30)

    def calculate_trade_cost(
        self,
        n_contracts: int,
        n_spy_shares: int,
        vix: float | None = None,
    ) -> TradeCost:
        """
        Calculate one-way (open OR close) transaction cost.
        Double this for a round-trip.
        """
        multiplier = 2.0 if (vix is not None and vix > self._vix_threshold) else 1.0

        es_commission = n_contracts * self._es_commission
        es_spread = n_contracts * self._es_spread_pts * self._es_point_value * multiplier
        spy_spread = n_spy_shares * self._spy_spread * multiplier

        return TradeCost(
            es_commission=es_commission,
            es_spread_cost=es_spread,
            spy_spread_cost=spy_spread,
            total=es_commission + es_spread + spy_spread,
        )

    def calculate_borrow_cost(
        self,
        n_spy_shares: int,
        spy_price: float,
        holding_days: int,
        annual_rate: float | None = None,
    ) -> BorrowCost:
        """Borrow cost for short SPY position (reverse arb only)."""
        rate = annual_rate if annual_rate is not None else self._borrow_rate
        short_value = n_spy_shares * spy_price
        daily = short_value * rate / 365.0
        total = daily * holding_days

        return BorrowCost(
            daily_cost=daily,
            total_cost=total,
            holding_days=holding_days,
        )

    def calculate_daily_borrow_cost(
        self,
        n_spy_shares: int,
        spy_price: float,
        annual_rate: float | None = None,
    ) -> float:
        """Daily borrow cost for short SPY."""
        rate = annual_rate if annual_rate is not None else self._borrow_rate
        return n_spy_shares * spy_price * rate / 365.0

    def calculate_spread_trade_cost(
        self,
        n_pairs: int,
        vix: float | None = None,
    ) -> float:
        """
        Transaction cost for calendar spread (near + far leg).
        Both legs are ES futures.
        """
        multiplier = 2.0 if (vix is not None and vix > self._vix_threshold) else 1.0
        commission = n_pairs * 2 * self._es_commission
        spread_cost = n_pairs * 2 * self._es_spread_pts * self._es_point_value * multiplier
        return commission + spread_cost
