from __future__ import annotations

import time
from datetime import date, datetime

import httpx
import pandas as pd

from config import get_config
from data.downloader import get_active_contracts, _api_key, POLYGON_BASE
from data.sofr import get_sofr_series
from data.dividends import DividendPredictor
from models.theoretical_basis import TheoreticalBasis
from models.signals import BasisSignal, Direction


class BasisMonitor:
    """
    Real-time basis monitoring.
    Polls Polygon.io for latest prices and computes live basis metrics.
    """

    def __init__(self, poll_interval_sec: int = 60):
        self._interval = poll_interval_sec
        self._basis_model = TheoreticalBasis()
        self._signal_gen = BasisSignal()
        self._div_predictor = DividendPredictor()
        self._mispricing_history: list[float] = []
        self._alert_triggered = False

    def _fetch_latest_price(self, ticker: str) -> float | None:
        api_key = _api_key()
        url = f"{POLYGON_BASE}/v2/last/trade/{ticker}"
        try:
            resp = httpx.get(url, params={"apiKey": api_key}, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            return data.get("results", {}).get("p")
        except Exception as e:
            print(f"Error fetching {ticker}: {e}")
            return None

    def _fetch_snapshot(self, ticker: str) -> dict | None:
        api_key = _api_key()
        url = f"{POLYGON_BASE}/v2/snapshot/locale/us/markets/stocks/tickers/{ticker}"
        try:
            resp = httpx.get(url, params={"apiKey": api_key}, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            return data.get("ticker", {})
        except Exception:
            return None

    def check_once(self) -> dict | None:
        """Perform a single basis check."""
        today = date.today()
        contracts = get_active_contracts(today, n_contracts=2)
        if not contracts:
            print("No active contracts found")
            return None

        contract = contracts[0]
        days_to_expiry = (contract["expiry_date"] - today).days

        spy_price = self._fetch_latest_price("SPY")
        es_price = self._fetch_latest_price(contract["polygon_ticker"])

        if spy_price is None or es_price is None:
            print("Could not fetch prices")
            return None

        sofr = get_sofr_series()
        sofr_rate = sofr.iloc[-1] if not sofr.empty else 0.04

        expected_divs = self._div_predictor.get_expected_dividends(
            today, contract["expiry_date"], as_of=today
        )

        result = self._basis_model.calculate(
            spy_price, es_price, sofr_rate, days_to_expiry,
            expected_divs, as_of_date=today,
        )

        self._mispricing_history.append(result.mispricing)
        lookback = get_config("basis_arb.lookback_window", 20)

        z_score = float("nan")
        if len(self._mispricing_history) >= lookback:
            series = pd.Series(self._mispricing_history)
            z_scores = self._signal_gen.compute_z_scores(series)
            z_score = z_scores.iloc[-1]

        entry_z = get_config("basis_arb.entry_threshold", 1.5)
        alert = abs(z_score) > entry_z if not pd.isna(z_score) else False

        snapshot = {
            "timestamp": datetime.now().isoformat(),
            "contract": contract["ticker"],
            "days_to_expiry": days_to_expiry,
            "spy_price": spy_price,
            "es_price": es_price,
            "s_index": result.s_index,
            "theoretical_basis": result.theoretical_basis,
            "actual_basis": result.actual_basis,
            "mispricing": result.mispricing,
            "z_score": z_score,
            "sofr_rate": sofr_rate,
            "alert": alert,
        }

        self._print_snapshot(snapshot)
        return snapshot

    def _print_snapshot(self, s: dict) -> None:
        print(f"\n{'='*60}")
        print(f"  Basis Monitor - {s['timestamp']}")
        print(f"{'='*60}")
        print(f"  Contract: {s['contract']}  (expires in {s['days_to_expiry']} days)")
        print(f"  SPY: ${s['spy_price']:.2f}  |  ES: {s['es_price']:.2f}")
        print(f"  S&P Index (est): {s['s_index']:.2f}")
        print(f"  SOFR: {s['sofr_rate']:.4f}")
        print(f"  ---")
        print(f"  Theoretical Basis: {s['theoretical_basis']:.2f} pts")
        print(f"  Actual Basis:      {s['actual_basis']:.2f} pts")
        print(f"  Mispricing:        {s['mispricing']:.2f} pts")
        print(f"  Z-Score:           {s['z_score']:.2f}")
        if s["alert"]:
            print(f"  *** ALERT: Z-Score breach! Trade signal detected ***")
        print(f"{'='*60}")

    def run(self) -> None:
        """Run continuous monitoring loop."""
        print("Starting basis monitor...")
        print(f"Poll interval: {self._interval} seconds")
        print("Press Ctrl+C to stop\n")

        try:
            while True:
                self.check_once()
                time.sleep(self._interval)
        except KeyboardInterrupt:
            print("\nMonitor stopped.")
