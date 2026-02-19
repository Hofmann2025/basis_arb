#!/usr/bin/env python3
"""
Live Basis Monitor Entry Point

Usage:
    # Single check
    python main_monitor.py check

    # Continuous monitoring (every 60 seconds)
    python main_monitor.py watch

    # Custom interval
    python main_monitor.py watch --interval 30

Environment:
    POLYGON_API_KEY: Your Polygon.io API key
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import load_config


def cmd_check(args: argparse.Namespace) -> None:
    """Perform a single basis check."""
    from live.monitor import BasisMonitor

    monitor = BasisMonitor()
    snapshot = monitor.check_once()

    if snapshot is None:
        print("Could not retrieve market data. Check API key and market hours.")
        sys.exit(1)


def cmd_watch(args: argparse.Namespace) -> None:
    """Run continuous monitoring."""
    from live.monitor import BasisMonitor

    monitor = BasisMonitor(poll_interval_sec=args.interval)
    monitor.run()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ES/SPY Basis Monitor"
    )
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Single check
    check_parser = subparsers.add_parser("check", help="Single basis check")
    check_parser.set_defaults(func=cmd_check)

    # Continuous watch
    watch_parser = subparsers.add_parser("watch", help="Continuous monitoring")
    watch_parser.add_argument("--interval", type=int, default=60,
                              help="Poll interval in seconds (default: 60)")
    watch_parser.set_defaults(func=cmd_watch)

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        return

    load_config()
    args.func(args)


if __name__ == "__main__":
    main()
