"""Plotting utilities."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backtest import BacktestResult, run_backtest
from wfa import BB_DEV_GRID, BB_PERIOD_GRID, FoldWindow, generate_folds, slice_with_warmup


def plot_equity_curve(
    result: BacktestResult,
    path: str | Path,
    start_cash: float,
) -> None:
    """Portfolio value with buy/sell trade markers."""
    equity = result.equity
    if equity.empty:
        return

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(equity.index, equity.values, color="#2563eb", linewidth=1.2, label="Equity")

    if result.trade_dates:
        buys_x, buys_y, sells_x, sells_y = [], [], [], []
        for dt, price, side in zip(
            result.trade_dates, result.trade_prices, result.trade_sides
        ):
            eq_val = equity.asof(dt)
            y = float(eq_val) if pd.notna(eq_val) else price
            if side == "buy":
                buys_x.append(dt)
                buys_y.append(y)
            else:
                sells_x.append(dt)
                sells_y.append(y)
        if buys_x:
            ax.scatter(buys_x, buys_y, marker="^", color="#16a34a", s=70, zorder=5, label="Buy")
        if sells_x:
            ax.scatter(sells_x, sells_y, marker="v", color="#dc2626", s=70, zorder=5, label="Sell")

    ax.set_title("Equity Curve")
    ax.set_xlabel("Date")
    ax.set_ylabel(f"Portfolio Value (INR, start={start_cash:,.0f})")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_drawdown(result: BacktestResult, path: str | Path) -> None:
    """Drawdown (%) over time."""
    dd = result.drawdown_pct
    if dd.empty:
        return

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.fill_between(dd.index, dd.values, 0, color="#dc2626", alpha=0.4)
    ax.plot(dd.index, dd.values, color="#b91c1c", linewidth=1.0)
    ax.set_title("Drawdown Over Time")
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown (%)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_wfa_summary(wfa_df: pd.DataFrame, path: str | Path) -> None:
    """Grouped bar chart: IS vs OOS Sharpe per fold."""
    if wfa_df.empty:
        return

    folds = wfa_df["fold"].astype(int).tolist()
    is_sh = wfa_df["is_sharpe"].fillna(0).astype(float).tolist()
    oos_sh = wfa_df["oos_sharpe"].fillna(0).astype(float).tolist()

    x = np.arange(len(folds))
    width = 0.35

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(x - width / 2, is_sh, width, label="IS Sharpe", color="#3b82f6")
    ax.bar(x + width / 2, oos_sh, width, label="OOS Sharpe", color="#f59e0b")
    ax.set_xticks(x)
    ax.set_xticklabels([str(f) for f in folds])
    ax.set_xlabel("Fold")
    ax.set_ylabel("Sharpe Ratio")
    ax.set_title("WFA Summary: IS vs OOS Sharpe by Fold")
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def build_oos_sharpe_heatmap(
    df: pd.DataFrame,
    rsi_period: int = 14,
    folds: list[FoldWindow] | None = None,
) -> pd.DataFrame:
    """Mean OOS Sharpe across WFA folds for each (bb_period, bb_dev)."""
    if folds is None:
        folds = generate_folds(df.index)

    matrix = pd.DataFrame(index=BB_PERIOD_GRID, columns=BB_DEV_GRID, dtype=float)

    for bb_p in BB_PERIOD_GRID:
        for bb_d in BB_DEV_GRID:
            sharpes: list[float] = []
            for window in folds:
                oos_df = slice_with_warmup(df, window.oos_start, window.oos_end)
                if len(oos_df) < 20:
                    continue
                result = run_backtest(
                    oos_df,
                    bb_period=bb_p,
                    bb_dev=bb_d,
                    rsi_period=rsi_period,
                    eval_start=window.oos_start,
                )
                if result.sharpe is not None:
                    sharpes.append(result.sharpe)
            matrix.loc[bb_p, bb_d] = float(np.mean(sharpes)) if sharpes else np.nan

    return matrix


def plot_parameter_heatmap(
    heatmap: pd.DataFrame,
    path: str | Path,
    rsi_period: int = 14,
) -> None:
    """OOS Sharpe heatmap over bb_period × bb_dev."""
    data = heatmap.astype(float).values

    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(data, aspect="auto", cmap="RdYlGn", origin="lower")

    ax.set_xticks(range(len(heatmap.columns)))
    ax.set_xticklabels(heatmap.columns)
    ax.set_yticks(range(len(heatmap.index)))
    ax.set_yticklabels(heatmap.index)
    ax.set_xlabel("bb_dev")
    ax.set_ylabel("bb_period")
    ax.set_title(f"OOS Sharpe Heatmap (mean across folds, rsi={rsi_period})")

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            if np.isnan(val):
                continue
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7)

    fig.colorbar(im, ax=ax, label="Sharpe")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
