from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from config import get_config
from data.downloader import get_active_contracts, get_expiry_date
from data.dividends import DividendPredictor
from data.sofr import get_sofr_series
from data.storage import load_parquet
from models.theoretical_basis import TheoreticalBasis
from models.signals import BasisSignal, Direction
from backtest.costs import CostModel
from backtest.position import PositionManager
from backtest.metrics import PerformanceMetrics, PerformanceReport


class BacktestEngine:
    """
    Bar-by-bar backtest engine for ES/SPY basis arbitrage.

    P&L accounting model:
    - Cash only changes from: interest, trade costs, and realized P&L on close.
    - Unrealized P&L is tracked separately for equity/drawdown reporting.
    - On position close, full entry-to-exit P&L is realized into cash.
    - Dividends and borrow costs accumulate inside the position and are
      realized on close (included in PositionManager.close_position net_pnl).

    Flow per day:
    1. Determine active contract (roll before expiry)
    2. Process dividends and borrow costs
    3. Calculate theoretical basis and mispricing
    4. Generate z-score signal
    5. Execute trades
    6. Compute equity = cash + unrealized P&L
    """

    def __init__(
        self,
        initial_capital: float | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        use_theoretical: bool = True,
    ):
        self._capital = (
            initial_capital if initial_capital is not None
            else get_config("backtest.initial_capital", 5_000_000)
        )
        self._start = pd.Timestamp(
            start_date or get_config("backtest.start_date", "2015-01-01")
        )
        self._end = pd.Timestamp(
            end_date or get_config("backtest.end_date", "2025-02-01")
        )
        self._use_theoretical = use_theoretical

        self._point_value = get_config("costs.es_point_value", 50)

        self._basis_model = TheoreticalBasis()
        self._signal_gen = BasisSignal()
        self._cost_model = CostModel()
        self._position_mgr = PositionManager(point_value=self._point_value)
        self._div_predictor = DividendPredictor()
        self._metrics_calc = PerformanceMetrics()

        self._expiry_buffer = get_config("basis_arb.days_before_expiry_close", 5)
        self._max_dd_halt = get_config("risk.max_drawdown_halt", 0.08)
        self._dd_cooldown_days = 10

    def run(self) -> BacktestResult:
        """Execute full backtest and return results."""
        spy_data = self._load_spy()
        sofr_series = get_sofr_series(
            self._start.strftime("%Y-%m-%d"),
            self._end.strftime("%Y-%m-%d"),
        )
        futures_data = self._load_all_futures()
        div_df = self._load_dividends()

        trading_days = spy_data.index[
            (spy_data.index >= self._start) & (spy_data.index <= self._end)
        ]

        daily_records = []
        cash = self._capital
        peak_equity = self._capital
        halted = False
        halt_day_counter = 0
        mispricing_history = pd.Series(dtype=float)

        prev_contract_ticker: str | None = None

        for day in trading_days:
            day_date = day.date() if hasattr(day, "date") else day

            spy_price = spy_data.loc[day, "close"]

            active = get_active_contracts(day_date, n_contracts=2)
            contract, days_to_expiry = self._pick_contract(
                active, day_date, futures_data
            )

            if contract is None:
                equity = cash + self._unrealized_pnl(None, 0, 0)
                daily_records.append(self._flat_record(day_date, spy_price, cash, equity))
                continue

            contract_ticker = contract["ticker"]

            # -- Contract roll detection: reset prev price tracking --
            if contract_ticker != prev_contract_ticker:
                prev_contract_ticker = contract_ticker

            es_df = futures_data.get(contract_ticker)
            if es_df is None or day not in es_df.index:
                equity = cash + self._unrealized_pnl(None, 0, 0)
                daily_records.append(self._flat_record(day_date, spy_price, cash, equity))
                continue

            es_price = es_df.loc[day, "close"]
            sofr_rate = sofr_series.get(
                day, sofr_series.get(pd.Timestamp(day_date), 0.04)
            )
            if pd.isna(sofr_rate):
                sofr_rate = 0.04

            # -- Dividends and borrow cost (accumulate inside position) --
            div_amount = self._check_dividend(day_date, div_df)
            borrow_cost = 0.0
            if self._position_mgr.has_position:
                pos = self._position_mgr.current_position
                is_reverse = pos.direction == Direction.LONG_ES_SHORT_SPY
                if is_reverse:
                    borrow_cost = self._cost_model.calculate_daily_borrow_cost(
                        pos.n_spy_shares, spy_price
                    )
                self._position_mgr.update_daily(
                    es_price, spy_price, div_amount, borrow_cost
                )

            # -- Cash interest on uninvested cash --
            uninvested = max(cash, 0)
            cash_interest = uninvested * sofr_rate / 365.0
            cash += cash_interest

            # -- Basis calculation --
            if self._use_theoretical:
                expected_divs = self._div_predictor.get_expected_dividends(
                    day_date, contract["expiry_date"], as_of=day_date
                )
                basis_result = self._basis_model.calculate(
                    spy_price, es_price, sofr_rate, days_to_expiry,
                    expected_divs, as_of_date=day_date,
                )
            else:
                basis_result = self._basis_model.calculate_simple(
                    spy_price, es_price, as_of_date=day_date
                )

            mispricing_history[day] = basis_result.mispricing

            # -- Z-score (O(1) per bar) --
            current_z = self._signal_gen.compute_current_z(mispricing_history)

            # -- Equity = cash + unrealized P&L --
            unrealized = self._unrealized_pnl(es_price, spy_price, borrow_cost)
            equity = cash + unrealized

            if equity > peak_equity:
                peak_equity = equity
            dd = (peak_equity - equity) / peak_equity if peak_equity > 0 else 0

            # -- Drawdown halt with cooldown recovery --
            if halted:
                halt_day_counter += 1
                if halt_day_counter >= self._dd_cooldown_days and dd < self._max_dd_halt:
                    halted = False
                    halt_day_counter = 0
            elif dd > self._max_dd_halt:
                halted = True
                halt_day_counter = 0

            # -- Signal --
            signal = self._signal_gen.generate_signal(
                current_z=current_z,
                mispricing=basis_result.mispricing,
                current_date=day_date,
                days_to_expiry=days_to_expiry,
                has_position=self._position_mgr.has_position,
                position_direction=self._position_mgr.position_direction,
                holding_days=self._position_mgr.holding_days,
            )

            # -- Execution --
            if not halted:
                cash = self._execute_signal(
                    signal, day_date, es_price, spy_price, cash, current_z
                )

            # Recompute equity after possible trade
            unrealized = self._unrealized_pnl(es_price, spy_price, borrow_cost)
            equity = cash + unrealized

            daily_records.append({
                "date": day_date,
                "spy_price": spy_price,
                "es_price": es_price,
                "contract": contract_ticker,
                "sofr_rate": sofr_rate,
                "days_to_expiry": days_to_expiry,
                "theoretical_basis": basis_result.theoretical_basis,
                "actual_basis": basis_result.actual_basis,
                "mispricing": basis_result.mispricing,
                "z_score": current_z,
                "signal": int(signal.direction),
                "signal_reason": signal.reason,
                "has_position": self._position_mgr.has_position,
                "position_direction": int(self._position_mgr.position_direction),
                "cash": cash,
                "unrealized_pnl": unrealized,
                "equity": equity,
                "drawdown": dd,
                "halted": halted,
            })

        # Build result
        records_df = pd.DataFrame(daily_records)
        if records_df.empty:
            return BacktestResult.empty()

        records_df = records_df.set_index("date")
        records_df["daily_return"] = records_df["equity"].pct_change().fillna(0)

        report = self._metrics_calc.calculate(
            records_df["daily_return"],
            self._position_mgr.closed_trades,
        )

        return BacktestResult(
            daily_data=records_df,
            trades=pd.DataFrame(self._position_mgr.closed_trades),
            report=report,
            config={
                "initial_capital": self._capital,
                "start_date": str(self._start.date()),
                "end_date": str(self._end.date()),
                "use_theoretical": self._use_theoretical,
            },
        )

    def _unrealized_pnl(
        self,
        es_price: float | None,
        spy_price: float,
        borrow_cost: float,
    ) -> float:
        """Compute mark-to-market unrealized P&L for the open position."""
        if not self._position_mgr.has_position or es_price is None:
            return 0.0

        pos = self._position_mgr.current_position
        d = int(pos.direction)

        es_pnl = (
            (es_price - pos.entry_es_price)
            * self._point_value
            * pos.n_contracts
            * d
        )
        spy_pnl = (
            (spy_price - pos.entry_spy_price)
            * pos.n_spy_shares
            * (-d)
        )

        return (
            es_pnl
            + spy_pnl
            + pos.cumulative_dividends
            - pos.cumulative_borrow_cost
            - pos.entry_cost
        )

    def _load_spy(self) -> pd.DataFrame:
        df = load_parquet("spy", "SPY_day")
        if df is None:
            raise FileNotFoundError(
                "SPY daily data not found. Run downloader first."
            )
        return df

    def _load_all_futures(self) -> dict[str, pd.DataFrame]:
        from data.storage import list_parquet_files
        result = {}
        for name in list_parquet_files("futures"):
            if name.endswith("_day"):
                ticker = name.replace("_day", "")
                df = load_parquet("futures", name)
                if df is not None:
                    result[ticker] = df
        return result

    def _load_dividends(self) -> pd.DataFrame | None:
        return load_parquet("dividends", "spy_dividends")

    def _pick_contract(
        self,
        active_contracts: list[dict],
        current_date: date,
        futures_data: dict[str, pd.DataFrame],
    ) -> tuple[dict | None, int]:
        """
        Pick the appropriate front-month contract.
        Switch to next contract when within expiry_buffer of expiry.
        """
        for contract in active_contracts:
            expiry = contract["expiry_date"]
            days = (expiry - current_date).days
            if days > self._expiry_buffer and contract["ticker"] in futures_data:
                return contract, days

        for contract in active_contracts:
            if contract["ticker"] in futures_data:
                days = (contract["expiry_date"] - current_date).days
                return contract, days

        return None, 0

    def _check_dividend(self, day_date: date, div_df: pd.DataFrame | None) -> float:
        if div_df is None:
            return 0.0
        if "ex_dividend_date" not in div_df.columns:
            return 0.0
        matches = div_df[div_df["ex_dividend_date"].dt.date == day_date]
        if matches.empty:
            return 0.0
        return matches["amount"].sum()

    def _execute_signal(
        self,
        signal,
        day_date: date,
        es_price: float,
        spy_price: float,
        cash: float,
        z_score: float,
    ) -> float:
        mgr = self._position_mgr

        # Close existing position -> realize full P&L into cash
        if mgr.has_position and signal.direction == Direction.FLAT:
            close_cost = self._cost_model.calculate_trade_cost(
                mgr.current_position.n_contracts,
                mgr.current_position.n_spy_shares,
            )
            _, summary = mgr.close_position(
                timestamp=day_date,
                es_price=es_price,
                spy_price=spy_price,
                cost=close_cost.total,
                z_score=z_score,
                reason=signal.reason,
            )
            cash += summary["net_pnl"]
            return cash

        # Open new position -> deduct entry costs from cash
        if not mgr.has_position and signal.direction != Direction.FLAT:
            sizing = self._signal_gen.compute_position_size(
                direction=signal.direction,
                capital=cash,
                es_price=es_price,
                spy_price=spy_price,
            )
            open_cost = self._cost_model.calculate_trade_cost(
                sizing.n_contracts, sizing.n_spy_shares
            )
            mgr.open_position(
                timestamp=day_date,
                direction=signal.direction,
                n_contracts=sizing.n_contracts,
                n_spy_shares=sizing.n_spy_shares,
                es_price=es_price,
                spy_price=spy_price,
                cost=open_cost.total,
                z_score=z_score,
                reason=signal.reason,
            )
            # Entry cost is tracked inside position; do NOT deduct from cash here
            # because unrealized P&L already includes -entry_cost.
            # Cash stays the same; equity drops by the cost via unrealized_pnl.
            return cash

        return cash

    def _flat_record(
        self, day_date: date, spy_price: float, cash: float, equity: float
    ) -> dict:
        return {
            "date": day_date,
            "spy_price": spy_price,
            "es_price": float("nan"),
            "contract": "",
            "sofr_rate": float("nan"),
            "days_to_expiry": 0,
            "theoretical_basis": float("nan"),
            "actual_basis": float("nan"),
            "mispricing": float("nan"),
            "z_score": float("nan"),
            "signal": 0,
            "signal_reason": "no_data",
            "has_position": False,
            "position_direction": 0,
            "cash": cash,
            "unrealized_pnl": 0.0,
            "equity": equity,
            "drawdown": 0.0,
            "halted": False,
        }


class BacktestResult:
    """Container for backtest outputs."""

    def __init__(
        self,
        daily_data: pd.DataFrame,
        trades: pd.DataFrame,
        report: PerformanceReport,
        config: dict,
    ):
        self.daily_data = daily_data
        self.trades = trades
        self.report = report
        self.config = config

    @classmethod
    def empty(cls) -> BacktestResult:
        return cls(
            daily_data=pd.DataFrame(),
            trades=pd.DataFrame(),
            report=PerformanceMetrics().calculate(pd.Series(dtype=float), []),
            config={},
        )

    def summary(self) -> str:
        r = self.report
        lines = [
            "=" * 60,
            "BASIS ARBITRAGE BACKTEST RESULTS",
            "=" * 60,
            f"Period: {self.config.get('start_date')} to {self.config.get('end_date')}",
            f"Initial Capital: ${self.config.get('initial_capital', 0):,.0f}",
            "",
            "--- Returns ---",
            f"Total Return: {r.total_return:.2%}",
            f"Annualized Return: {r.annualized_return:.2%}",
            "",
            "--- Risk ---",
            f"Annualized Volatility: {r.annualized_volatility:.2%}",
            f"Max Drawdown: {r.max_drawdown:.2%}",
            f"Max DD Duration: {r.max_drawdown_duration_days} days",
            "",
            "--- Risk-Adjusted ---",
            f"Sharpe Ratio: {r.sharpe_ratio:.2f}",
            f"Sortino Ratio: {r.sortino_ratio:.2f}",
            f"Calmar Ratio: {r.calmar_ratio:.2f}",
            "",
            "--- Trades ---",
            f"Total Trades: {r.total_trades}",
            f"Win Rate: {r.win_rate:.1%}",
            f"Avg Win: ${r.avg_win:,.2f}",
            f"Avg Loss: ${r.avg_loss:,.2f}",
            f"Profit Factor: {r.profit_factor:.2f}",
            f"Avg Holding Days: {r.avg_holding_days:.1f}",
            "",
            "--- Yearly Returns ---",
        ]
        for year, ret in r.yearly_returns.items():
            lines.append(f"  {year}: {ret:.2%}")
        lines.append("=" * 60)
        return "\n".join(lines)
