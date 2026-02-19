from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PerformanceReport:
    # Returns
    total_return: float
    annualized_return: float
    cumulative_returns: pd.Series

    # Risk
    annualized_volatility: float
    max_drawdown: float
    max_drawdown_duration_days: int

    # Risk-adjusted
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float

    # Trade stats
    total_trades: int
    win_rate: float
    avg_win: float
    avg_loss: float
    profit_factor: float
    avg_holding_days: float

    # Yearly breakdown
    yearly_returns: pd.Series


class PerformanceMetrics:
    """Calculate comprehensive performance metrics from daily returns."""

    def __init__(self, risk_free_rate: float = 0.04):
        self._rf = risk_free_rate

    def calculate(
        self,
        daily_returns: pd.Series,
        trades: list[dict],
    ) -> PerformanceReport:
        daily_returns = daily_returns.dropna()
        n_days = len(daily_returns)

        if n_days == 0:
            return self._empty_report()

        cumulative = (1 + daily_returns).cumprod()
        total_return = cumulative.iloc[-1] - 1

        n_years = n_days / 252
        ann_return = (1 + total_return) ** (1 / max(n_years, 0.01)) - 1
        ann_vol = daily_returns.std() * np.sqrt(252)

        # Drawdown
        peak = cumulative.cummax()
        drawdown = (cumulative - peak) / peak
        max_dd = abs(drawdown.min())
        dd_duration = self._max_drawdown_duration(drawdown)

        # Sharpe
        daily_rf = self._rf / 252
        excess = daily_returns - daily_rf
        sharpe = (
            excess.mean() / excess.std() * np.sqrt(252)
            if excess.std() > 0 else 0.0
        )

        # Sortino
        downside = daily_returns[daily_returns < daily_rf] - daily_rf
        downside_std = np.sqrt((downside**2).mean()) * np.sqrt(252) if len(downside) > 0 else 1e-10
        sortino = (ann_return - self._rf) / downside_std

        # Calmar
        calmar = ann_return / max_dd if max_dd > 0 else 0.0

        # Trade statistics
        trade_stats = self._trade_stats(trades)

        # Yearly
        yearly = self._yearly_returns(daily_returns)

        return PerformanceReport(
            total_return=total_return,
            annualized_return=ann_return,
            cumulative_returns=cumulative,
            annualized_volatility=ann_vol,
            max_drawdown=max_dd,
            max_drawdown_duration_days=dd_duration,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            calmar_ratio=calmar,
            yearly_returns=yearly,
            **trade_stats,
        )

    def _max_drawdown_duration(self, drawdown: pd.Series) -> int:
        is_dd = drawdown < 0
        if not is_dd.any():
            return 0

        groups = (~is_dd).cumsum()
        dd_groups = groups[is_dd]
        if dd_groups.empty:
            return 0

        durations = dd_groups.groupby(dd_groups).count()
        return int(durations.max())

    def _trade_stats(self, trades: list[dict]) -> dict:
        if not trades:
            return {
                "total_trades": 0,
                "win_rate": 0.0,
                "avg_win": 0.0,
                "avg_loss": 0.0,
                "profit_factor": 0.0,
                "avg_holding_days": 0.0,
            }

        pnls = [t["net_pnl"] for t in trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]
        holding = [t["holding_days"] for t in trades]

        total_wins = sum(wins) if wins else 0
        total_losses = abs(sum(losses)) if losses else 0

        return {
            "total_trades": len(trades),
            "win_rate": len(wins) / len(trades) if trades else 0.0,
            "avg_win": np.mean(wins) if wins else 0.0,
            "avg_loss": np.mean(losses) if losses else 0.0,
            "profit_factor": total_wins / total_losses if total_losses > 0 else float("inf"),
            "avg_holding_days": np.mean(holding) if holding else 0.0,
        }

    def _yearly_returns(self, daily_returns: pd.Series) -> pd.Series:
        if daily_returns.empty:
            return pd.Series(dtype=float)
        idx = daily_returns.index
        if isinstance(idx, pd.DatetimeIndex):
            year_groups = idx.year
        else:
            year_groups = pd.to_datetime(pd.Series(idx)).dt.year.values
        yearly = daily_returns.groupby(year_groups).apply(
            lambda x: (1 + x).prod() - 1
        )
        yearly.index.name = "year"
        return yearly

    def _empty_report(self) -> PerformanceReport:
        return PerformanceReport(
            total_return=0.0,
            annualized_return=0.0,
            cumulative_returns=pd.Series(dtype=float),
            annualized_volatility=0.0,
            max_drawdown=0.0,
            max_drawdown_duration_days=0,
            sharpe_ratio=0.0,
            sortino_ratio=0.0,
            calmar_ratio=0.0,
            total_trades=0,
            win_rate=0.0,
            avg_win=0.0,
            avg_loss=0.0,
            profit_factor=0.0,
            avg_holding_days=0.0,
            yearly_returns=pd.Series(dtype=float),
        )
