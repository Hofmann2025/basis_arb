from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd


def generate_text_report(result, output_dir: str = "output") -> Path:
    """Generate a text-based backtest report."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = out / f"backtest_report_{timestamp}.txt"

    content = result.summary()
    filepath.write_text(content)
    return filepath


def generate_trade_log(result, output_dir: str = "output") -> Path:
    """Export detailed trade log as CSV."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = out / f"trade_log_{timestamp}.csv"

    if not result.trades.empty:
        result.trades.to_csv(filepath, index=False)
    return filepath


def generate_daily_data(result, output_dir: str = "output") -> Path:
    """Export daily backtest data as CSV."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = out / f"daily_data_{timestamp}.csv"

    if not result.daily_data.empty:
        result.daily_data.to_csv(filepath)
    return filepath


def sensitivity_analysis(
    engine_class,
    param_name: str,
    param_values: list,
    base_kwargs: dict | None = None,
) -> pd.DataFrame:
    """
    Run backtest across different parameter values.
    Returns DataFrame with param value as index and key metrics as columns.
    """
    base_kwargs = base_kwargs or {}
    results = []

    for val in param_values:
        kwargs = {**base_kwargs, param_name: val}
        engine = engine_class(**kwargs)
        bt_result = engine.run()
        r = bt_result.report

        results.append({
            param_name: val,
            "total_return": r.total_return,
            "annualized_return": r.annualized_return,
            "sharpe_ratio": r.sharpe_ratio,
            "max_drawdown": r.max_drawdown,
            "total_trades": r.total_trades,
            "win_rate": r.win_rate,
            "profit_factor": r.profit_factor,
        })

    return pd.DataFrame(results).set_index(param_name)
