from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd


def plot_equity_curve(result, output_dir: str = "output") -> Path:
    """Plot equity curve with drawdown overlay."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    filepath = out / "equity_curve.png"

    df = result.daily_data
    if df.empty:
        return filepath

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), height_ratios=[3, 1], sharex=True)

    # Equity
    ax1 = axes[0]
    ax1.plot(df.index, df["equity"], linewidth=1, color="steelblue")
    ax1.set_ylabel("Equity ($)")
    ax1.set_title("Basis Arbitrage - Equity Curve")
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax1.grid(True, alpha=0.3)

    # Drawdown
    ax2 = axes[1]
    ax2.fill_between(df.index, df["drawdown"] * -100, 0, color="salmon", alpha=0.5)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Date")
    ax2.grid(True, alpha=0.3)

    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    plt.xticks(rotation=45)
    plt.tight_layout()
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return filepath


def plot_basis_analysis(result, output_dir: str = "output") -> Path:
    """Plot basis, mispricing, and z-score over time."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    filepath = out / "basis_analysis.png"

    df = result.daily_data
    if df.empty:
        return filepath

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

    # Actual vs theoretical basis
    ax1 = axes[0]
    ax1.plot(df.index, df["actual_basis"], label="Actual Basis", linewidth=0.8)
    ax1.plot(df.index, df["theoretical_basis"], label="Theoretical Basis",
             linewidth=0.8, linestyle="--")
    ax1.set_ylabel("Basis (index points)")
    ax1.set_title("Basis Analysis")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Mispricing
    ax2 = axes[1]
    ax2.plot(df.index, df["mispricing"], linewidth=0.8, color="purple")
    ax2.axhline(y=0, color="black", linestyle="-", linewidth=0.5)
    ax2.set_ylabel("Mispricing (index points)")
    ax2.grid(True, alpha=0.3)

    # Z-score with entry/exit bands
    ax3 = axes[2]
    ax3.plot(df.index, df["z_score"], linewidth=0.8, color="teal")
    ax3.axhline(y=1.5, color="red", linestyle="--", linewidth=0.8, label="Entry +1.5")
    ax3.axhline(y=-1.5, color="red", linestyle="--", linewidth=0.8, label="Entry -1.5")
    ax3.axhline(y=0.3, color="green", linestyle=":", linewidth=0.8, label="Exit +0.3")
    ax3.axhline(y=-0.3, color="green", linestyle=":", linewidth=0.8, label="Exit -0.3")
    ax3.axhline(y=0, color="black", linestyle="-", linewidth=0.5)
    ax3.set_ylabel("Z-Score")
    ax3.set_xlabel("Date")
    ax3.legend(loc="upper right", fontsize=8)
    ax3.grid(True, alpha=0.3)

    # Mark trades
    if not result.trades.empty:
        for _, trade in result.trades.iterrows():
            entry = trade.get("entry_date")
            exit_d = trade.get("exit_date")
            color = "green" if trade.get("net_pnl", 0) > 0 else "red"
            for ax in axes:
                if entry is not None:
                    ax.axvline(x=entry, color=color, alpha=0.2, linewidth=0.5)
                if exit_d is not None:
                    ax.axvline(x=exit_d, color=color, alpha=0.2, linewidth=0.5,
                               linestyle="--")

    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax3.xaxis.set_major_locator(mdates.YearLocator())
    plt.xticks(rotation=45)
    plt.tight_layout()
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return filepath


def plot_trade_distribution(result, output_dir: str = "output") -> Path:
    """Plot P&L distribution of closed trades."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    filepath = out / "trade_distribution.png"

    trades = result.trades
    if trades.empty or "net_pnl" not in trades.columns:
        return filepath

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # P&L histogram
    ax1 = axes[0]
    pnls = trades["net_pnl"]
    colors = ["green" if p > 0 else "red" for p in pnls]
    ax1.bar(range(len(pnls)), pnls, color=colors, alpha=0.7)
    ax1.axhline(y=0, color="black", linewidth=0.5)
    ax1.set_xlabel("Trade #")
    ax1.set_ylabel("Net P&L ($)")
    ax1.set_title("P&L by Trade")
    ax1.grid(True, alpha=0.3)

    # P&L distribution
    ax2 = axes[1]
    ax2.hist(pnls, bins=30, color="steelblue", alpha=0.7, edgecolor="white")
    ax2.axvline(x=0, color="black", linewidth=1)
    ax2.axvline(x=pnls.mean(), color="red", linestyle="--",
                label=f"Mean: ${pnls.mean():,.0f}")
    ax2.set_xlabel("Net P&L ($)")
    ax2.set_ylabel("Frequency")
    ax2.set_title("P&L Distribution")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return filepath


def plot_yearly_returns(result, output_dir: str = "output") -> Path:
    """Plot yearly returns as a bar chart."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    filepath = out / "yearly_returns.png"

    yearly = result.report.yearly_returns
    if yearly.empty:
        return filepath

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["green" if r > 0 else "red" for r in yearly]
    ax.bar(yearly.index.astype(str), yearly * 100, color=colors, alpha=0.7)
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.set_xlabel("Year")
    ax.set_ylabel("Return (%)")
    ax.set_title("Yearly Returns")
    ax.grid(True, alpha=0.3, axis="y")

    for i, (year, ret) in enumerate(yearly.items()):
        ax.text(i, ret * 100, f"{ret:.1%}", ha="center",
                va="bottom" if ret > 0 else "top", fontsize=9)

    plt.tight_layout()
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return filepath


def generate_all_charts(result, output_dir: str = "output") -> list[Path]:
    """Generate all visualization charts."""
    return [
        plot_equity_curve(result, output_dir),
        plot_basis_analysis(result, output_dir),
        plot_trade_distribution(result, output_dir),
        plot_yearly_returns(result, output_dir),
    ]
