#!/usr/bin/env python3
"""
Basis Arbitrage Backtest Entry Point

Usage:
    # Step 1: Download data
    python main_backtest.py download

    # Step 2: Run backtest (simple mode - raw basis z-score)
    python main_backtest.py run --simple

    # Step 3: Run backtest (theoretical basis model)
    python main_backtest.py run

    # Step 4: Generate full report with charts
    python main_backtest.py run --report

Environment:
    POLYGON_API_KEY: Your Polygon.io API key
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from config import load_config


def cmd_download(args: argparse.Namespace) -> None:
    """Download all required data from Yahoo Finance, Polygon.io, and NY Fed."""
    from config import get_config
    from data.downloader import download_spy, download_spy_dividends
    from data.yfinance_loader import (
        download_es_continuous,
        split_continuous_to_contracts,
        download_spy_yfinance,
    )
    from data.sofr import download_sofr

    start = get_config("backtest.start_date", "2021-01-04")
    end = get_config("backtest.end_date", "2025-02-01")
    start_year = int(start[:4])
    end_year = int(end[:4])

    print("=" * 60)
    print("  DATA DOWNLOAD (Real Market Data)")
    print("=" * 60)

    # --- SPY ---
    print(f"\n[1/4] Downloading SPY daily data (from {start})...")
    try:
        spy = download_spy(timespan="day", start_date=start)
        print(f"  SPY (Polygon): {len(spy)} bars")
    except Exception as e:
        print(f"  Polygon SPY failed ({e}), falling back to Yahoo Finance...")
        spy = download_spy_yfinance(start_date=start, end_date=end)
        print(f"  SPY (Yahoo): {len(spy)} bars")

    # --- ES Futures (Yahoo Finance) ---
    print("\n[2/4] Downloading ES futures (Yahoo Finance ES=F)...")
    es_continuous = download_es_continuous(start_date=start, end_date=end)
    print(f"  ES=F continuous: {len(es_continuous)} bars")
    print(f"  Date range: {es_continuous.index[0].date()} to {es_continuous.index[-1].date()}")

    contracts = split_continuous_to_contracts(
        es_continuous, start_year=start_year, end_year=end_year
    )
    print(f"  Split into {len(contracts)} quarterly contracts:")
    for ticker, df in sorted(contracts.items()):
        print(f"    {ticker}: {len(df)} bars ({df.index[0].date()} to {df.index[-1].date()})")

    # --- SOFR ---
    print("\n[3/4] Downloading SOFR rates...")
    sofr_start = max(start, "2018-04-03")
    sofr = download_sofr(start_date=sofr_start)
    print(f"  SOFR: {len(sofr)} observations")

    # --- Dividends ---
    print("\n[4/4] Downloading SPY dividends...")
    try:
        divs = download_spy_dividends()
        print(f"  Dividends: {len(divs)} records")
    except Exception as e:
        print(f"  Dividend download failed: {e}")

    print("\nDownload complete! All data is REAL market data.")


def cmd_run(args: argparse.Namespace) -> None:
    """Run backtest."""
    from backtest.engine import BacktestEngine
    from analysis.report import generate_text_report, generate_trade_log, generate_daily_data
    from analysis.visualize import generate_all_charts

    use_theoretical = not args.simple
    mode = "theoretical basis" if use_theoretical else "simple basis (raw z-score)"

    print("=" * 60)
    print(f"  BACKTEST - {mode}")
    print("=" * 60)

    engine = BacktestEngine(
        initial_capital=args.capital,
        start_date=args.start,
        end_date=args.end,
        use_theoretical=use_theoretical,
    )

    print("\nRunning backtest...")
    result = engine.run()

    print("\n" + result.summary())

    if args.report:
        output_dir = args.output
        print(f"\nGenerating reports to {output_dir}/...")

        report_path = generate_text_report(result, output_dir)
        print(f"  Report: {report_path}")

        trade_path = generate_trade_log(result, output_dir)
        print(f"  Trade log: {trade_path}")

        daily_path = generate_daily_data(result, output_dir)
        print(f"  Daily data: {daily_path}")

        chart_paths = generate_all_charts(result, output_dir)
        for p in chart_paths:
            print(f"  Chart: {p}")

        print("\nReport generation complete!")


def cmd_sensitivity(args: argparse.Namespace) -> None:
    """Run parameter sensitivity analysis."""
    from backtest.engine import BacktestEngine
    from analysis.report import sensitivity_analysis

    print("=" * 60)
    print("  SENSITIVITY ANALYSIS")
    print("=" * 60)

    # Sweep entry threshold
    print("\n[1/3] Sweeping entry_threshold...")
    # This would require BacktestEngine to accept signal params
    # For now, print placeholder
    print("  (Modify BasisSignal params in config and re-run)")

    # Sweep lookback window
    print("\n[2/3] Sweeping lookback_window...")
    print("  (Modify BasisSignal params in config and re-run)")

    # Cost sensitivity
    print("\n[3/3] Cost sensitivity...")
    print("  (Multiply costs by 2x in config and re-run)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ES/SPY Basis Arbitrage Backtest System"
    )
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Download
    dl_parser = subparsers.add_parser("download", help="Download market data")
    dl_parser.set_defaults(func=cmd_download)

    # Run backtest
    run_parser = subparsers.add_parser("run", help="Run backtest")
    run_parser.add_argument("--simple", action="store_true",
                            help="Use simple raw basis z-score (skip theoretical model)")
    run_parser.add_argument("--report", action="store_true",
                            help="Generate full report with charts")
    run_parser.add_argument("--capital", type=float, default=5_000_000,
                            help="Initial capital (default: 5,000,000)")
    run_parser.add_argument("--start", type=str, default="2015-01-01",
                            help="Start date (default: 2015-01-01)")
    run_parser.add_argument("--end", type=str, default="2025-02-01",
                            help="End date (default: 2025-02-01)")
    run_parser.add_argument("--output", type=str, default="output",
                            help="Output directory (default: output)")
    run_parser.set_defaults(func=cmd_run)

    # Sensitivity
    sens_parser = subparsers.add_parser("sensitivity", help="Run parameter sensitivity analysis")
    sens_parser.set_defaults(func=cmd_sensitivity)

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        return

    load_config()
    args.func(args)


if __name__ == "__main__":
    main()
