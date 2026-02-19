from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Literal

from models.signals import Direction


@dataclass(frozen=True)
class Trade:
    trade_id: int
    timestamp: date
    action: Literal["open", "close"]
    direction: Direction
    n_contracts: int
    n_spy_shares: int
    es_price: float
    spy_price: float
    cost: float
    reason: str
    z_score: float


@dataclass
class OpenPosition:
    trade_id: int
    entry_date: date
    direction: Direction
    n_contracts: int
    n_spy_shares: int
    entry_es_price: float
    entry_spy_price: float
    entry_cost: float
    holding_days: int = 0
    cumulative_pnl: float = 0.0
    cumulative_dividends: float = 0.0
    cumulative_borrow_cost: float = 0.0


class PositionManager:
    """
    Manages open positions and trade history.
    Supports at most one position at a time (for simplicity).
    """

    def __init__(self, point_value: int = 50):
        self._point_value = point_value
        self._current: OpenPosition | None = None
        self._trades: list[Trade] = []
        self._closed_pnl: list[dict] = []
        self._trade_counter = 0

    @property
    def has_position(self) -> bool:
        return self._current is not None

    @property
    def current_position(self) -> OpenPosition | None:
        return self._current

    @property
    def trades(self) -> list[Trade]:
        return list(self._trades)

    @property
    def closed_trades(self) -> list[dict]:
        return list(self._closed_pnl)

    @property
    def position_direction(self) -> Direction:
        if self._current is None:
            return Direction.FLAT
        return self._current.direction

    @property
    def holding_days(self) -> int:
        if self._current is None:
            return 0
        return self._current.holding_days

    def open_position(
        self,
        timestamp: date,
        direction: Direction,
        n_contracts: int,
        n_spy_shares: int,
        es_price: float,
        spy_price: float,
        cost: float,
        z_score: float,
        reason: str,
    ) -> Trade:
        if self._current is not None:
            raise RuntimeError("Cannot open position while another is active")

        self._trade_counter += 1
        trade = Trade(
            trade_id=self._trade_counter,
            timestamp=timestamp,
            action="open",
            direction=direction,
            n_contracts=n_contracts,
            n_spy_shares=n_spy_shares,
            es_price=es_price,
            spy_price=spy_price,
            cost=cost,
            reason=reason,
            z_score=z_score,
        )
        self._trades.append(trade)

        self._current = OpenPosition(
            trade_id=self._trade_counter,
            entry_date=timestamp,
            direction=direction,
            n_contracts=n_contracts,
            n_spy_shares=n_spy_shares,
            entry_es_price=es_price,
            entry_spy_price=spy_price,
            entry_cost=cost,
        )
        return trade

    def close_position(
        self,
        timestamp: date,
        es_price: float,
        spy_price: float,
        cost: float,
        z_score: float,
        reason: str,
    ) -> tuple[Trade, dict]:
        if self._current is None:
            raise RuntimeError("No position to close")

        pos = self._current

        es_pnl = (
            (es_price - pos.entry_es_price)
            * self._point_value
            * pos.n_contracts
            * int(pos.direction)
        )
        spy_pnl = (
            (spy_price - pos.entry_spy_price)
            * pos.n_spy_shares
            * (-int(pos.direction))
        )

        gross_pnl = es_pnl + spy_pnl + pos.cumulative_dividends
        total_cost = pos.entry_cost + cost + pos.cumulative_borrow_cost
        net_pnl = gross_pnl - total_cost

        trade = Trade(
            trade_id=pos.trade_id,
            timestamp=timestamp,
            action="close",
            direction=pos.direction,
            n_contracts=pos.n_contracts,
            n_spy_shares=pos.n_spy_shares,
            es_price=es_price,
            spy_price=spy_price,
            cost=cost,
            reason=reason,
            z_score=z_score,
        )
        self._trades.append(trade)

        summary = {
            "trade_id": pos.trade_id,
            "direction": int(pos.direction),
            "entry_date": pos.entry_date,
            "exit_date": timestamp,
            "holding_days": pos.holding_days,
            "n_contracts": pos.n_contracts,
            "n_spy_shares": pos.n_spy_shares,
            "entry_es": pos.entry_es_price,
            "exit_es": es_price,
            "entry_spy": pos.entry_spy_price,
            "exit_spy": spy_price,
            "es_pnl": es_pnl,
            "spy_pnl": spy_pnl,
            "dividends": pos.cumulative_dividends,
            "borrow_cost": pos.cumulative_borrow_cost,
            "trade_cost": total_cost,
            "gross_pnl": gross_pnl,
            "net_pnl": net_pnl,
        }
        self._closed_pnl.append(summary)

        self._current = None
        return trade, summary

    def update_daily(
        self,
        es_price: float,
        spy_price: float,
        dividend_amount: float = 0.0,
        borrow_cost: float = 0.0,
    ) -> float:
        """
        Update position for a new day. Returns daily mark-to-market P&L.
        """
        if self._current is None:
            return 0.0

        pos = self._current
        direction = int(pos.direction)

        # Daily P&L from price changes is handled by engine
        # Here we track dividends and borrow costs
        if dividend_amount > 0:
            # Long SPY receives dividends, short SPY pays
            div_effect = dividend_amount * pos.n_spy_shares * (-direction)
            pos.cumulative_dividends += div_effect

        pos.cumulative_borrow_cost += borrow_cost
        pos.holding_days += 1

        return 0.0  # actual P&L computed by engine
