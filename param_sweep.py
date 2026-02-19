"""Parameter sweep for basis arbitrage optimization."""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import config as config_module

config_module.load_config()


def _set_config(key: str, value):
    """Set a nested config value like 'basis_arb.lookback_window'."""
    cfg = config_module._CONFIG_CACHE
    keys = key.split(".")
    current = cfg
    for k in keys[:-1]:
        current = current[k]
    current[keys[-1]] = value


def run_single(
    lookback: int,
    entry_thresh: float,
    exit_thresh: float,
    max_hold: int,
    max_contracts: int,
) -> dict:
    """Run one backtest with given params and return summary stats."""
    _set_config("basis_arb.lookback_window", lookback)
    _set_config("basis_arb.entry_threshold", entry_thresh)
    _set_config("basis_arb.exit_threshold", exit_thresh)
    _set_config("basis_arb.max_hold_days", max_hold)
    _set_config("basis_arb.max_contracts", max_contracts)

    from backtest.engine import BacktestEngine
    from models.signals import BasisSignal

    engine = BacktestEngine(
        initial_capital=5_000_000,
        start_date="2021-01-04",
        end_date="2025-02-01",
        use_theoretical=True,
    )
    engine._signal_gen = BasisSignal(
        lookback_window=lookback,
        entry_threshold=entry_thresh,
        exit_threshold=exit_thresh,
        max_hold_days=max_hold,
    )

    result = engine.run()
    r = result.report
    trades_df = result.trades

    trade_pnl = 0.0
    n_trades = 0
    n_wins = 0
    if not trades_df.empty and "net_pnl" in trades_df.columns:
        trade_pnl = trades_df["net_pnl"].sum()
        n_trades = len(trades_df)
        n_wins = (trades_df["net_pnl"] > 0).sum()

    return {
        "lookback": lookback,
        "entry_thresh": entry_thresh,
        "exit_thresh": exit_thresh,
        "max_hold": max_hold,
        "max_contracts": max_contracts,
        "total_return": r.total_return,
        "annual_return": r.annualized_return,
        "max_dd": r.max_drawdown,
        "sharpe": r.sharpe_ratio,
        "n_trades": n_trades,
        "win_rate": n_wins / n_trades if n_trades > 0 else 0,
        "profit_factor": r.profit_factor,
        "avg_hold_days": r.avg_holding_days,
        "trade_pnl": trade_pnl,
        "avg_pnl_per_trade": trade_pnl / n_trades if n_trades > 0 else 0,
    }


def main():
    lookbacks = [10, 15, 20, 30]
    entry_thresholds = [0.8, 1.0, 1.2, 1.5, 2.0]
    exit_thresholds = [0.2, 0.3, 0.5]
    max_holds = [15, 30, 60]
    max_contracts_list = [10, 15, 20]

    print("=" * 80)
    print("PHASE 1: Lookback + Entry/Exit Threshold Sweep")
    print("=" * 80)

    results = []
    combos = list(itertools.product(lookbacks, entry_thresholds, exit_thresholds))
    total = len(combos)

    for i, (lb, et, xt) in enumerate(combos):
        try:
            r = run_single(lb, et, xt, max_hold=30, max_contracts=10)
            results.append(r)
            pf = r["profit_factor"]
            pf_str = f"{pf:.2f}" if pf < 100 else "inf"
            print(
                f"[{i+1}/{total}] LB={lb:2d} Entry={et:.1f} Exit={xt:.1f} | "
                f"Trades={r['n_trades']:3d} WR={r['win_rate']:.0%} PF={pf_str:>6s} "
                f"AvgPnL=${r['avg_pnl_per_trade']:>7,.0f} Total=${r['trade_pnl']:>8,.0f}"
            )
        except Exception as e:
            print(f"[{i+1}/{total}] LB={lb} Entry={et} Exit={xt} | ERROR: {e}")

    if not results:
        print("No results!")
        return

    df = pd.DataFrame(results)
    df_sorted = df.sort_values("trade_pnl", ascending=False)

    print("\n" + "=" * 80)
    print("TOP 10 BY TRADE P&L:")
    print("=" * 80)
    cols = ["lookback", "entry_thresh", "exit_thresh", "n_trades", "win_rate",
            "profit_factor", "avg_pnl_per_trade", "trade_pnl", "avg_hold_days"]
    print(df_sorted[cols].head(10).to_string(index=False, float_format="%.2f"))

    df_quality = df[df["n_trades"] >= 10].sort_values("profit_factor", ascending=False)
    print("\n" + "=" * 80)
    print("TOP 10 BY PROFIT FACTOR (min 10 trades):")
    print("=" * 80)
    print(df_quality[cols].head(10).to_string(index=False, float_format="%.2f"))

    best = df_sorted.iloc[0]
    best_lb = int(best["lookback"])
    best_et = best["entry_thresh"]
    best_xt = best["exit_thresh"]

    print(f"\nBest from Phase 1: LB={best_lb}, Entry={best_et}, Exit={best_xt}")

    # Phase 2
    print("\n" + "=" * 80)
    print("PHASE 2: Max Hold + Max Contracts Sweep")
    print("=" * 80)

    results2 = []
    combos2 = list(itertools.product(max_holds, max_contracts_list))
    for i, (mh, mc) in enumerate(combos2):
        try:
            r = run_single(best_lb, best_et, best_xt, max_hold=mh, max_contracts=mc)
            results2.append(r)
            pf = r["profit_factor"]
            pf_str = f"{pf:.2f}" if pf < 100 else "inf"
            print(
                f"[{i+1}/{len(combos2)}] Hold={mh:2d} MaxC={mc:2d} | "
                f"Trades={r['n_trades']:3d} WR={r['win_rate']:.0%} PF={pf_str:>6s} "
                f"AvgPnL=${r['avg_pnl_per_trade']:>7,.0f} Total=${r['trade_pnl']:>8,.0f}"
            )
        except Exception as e:
            print(f"[{i+1}/{len(combos2)}] Hold={mh} MaxC={mc} | ERROR: {e}")

    if not results2:
        print("No Phase 2 results!")
        return

    df2 = pd.DataFrame(results2)
    df2_sorted = df2.sort_values("trade_pnl", ascending=False)
    cols2 = ["max_hold", "max_contracts", "n_trades", "win_rate",
             "profit_factor", "avg_pnl_per_trade", "trade_pnl", "avg_hold_days"]
    print("\nTOP 5 BY TRADE P&L:")
    print(df2_sorted[cols2].head(5).to_string(index=False, float_format="%.2f"))

    final = df2_sorted.iloc[0]
    print("\n" + "=" * 80)
    print("OPTIMAL PARAMETERS:")
    print("=" * 80)
    print(f"  lookback_window: {best_lb}")
    print(f"  entry_threshold: {best_et}")
    print(f"  exit_threshold: {best_xt}")
    print(f"  max_hold_days: {int(final['max_hold'])}")
    print(f"  max_contracts: {int(final['max_contracts'])}")
    print(f"  --- Results ---")
    print(f"  Trades: {int(final['n_trades'])}")
    print(f"  Win Rate: {final['win_rate']:.1%}")
    pf = final["profit_factor"]
    print(f"  Profit Factor: {pf:.2f}" if pf < 100 else f"  Profit Factor: inf")
    print(f"  Trade P&L: ${final['trade_pnl']:,.0f}")
    print(f"  Avg P&L/Trade: ${final['avg_pnl_per_trade']:,.0f}")
    print(f"  Avg Hold Days: {final['avg_hold_days']:.1f}")


if __name__ == "__main__":
    main()
