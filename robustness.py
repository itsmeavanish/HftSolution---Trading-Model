"""Robustness scoring (0–100) from WFA and parameter sensitivity."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from backtest import run_backtest
from wfa import (
    BB_DEV_GRID,
    BB_PERIOD_GRID,
    RSI_GRID,
    FoldWindow,
    compute_wfa_efficiency,
    generate_folds,
    slice_with_warmup,
)


@dataclass
class RobustnessScore:
    sub1_wfa_efficiency: float
    sub2_consistency: float
    sub3_sensitivity: float
    sub4_drawdown: float
    total: float
    wfa_efficiency: float
    fraction_profitable_oos: float
    sensitivity_cv: float
    max_oos_dd: float


def _grid_neighbors(value, grid: list) -> list:
    idx = grid.index(value)
    out = {value}
    if idx > 0:
        out.add(grid[idx - 1])
    if idx < len(grid) - 1:
        out.add(grid[idx + 1])
    return sorted(out)


def best_params_from_wfa(wfa_df: pd.DataFrame) -> tuple[int, float, int]:
    """Mode of per-fold best params."""
    if wfa_df.empty:
        return 20, 2.0, 14
    bb_period = int(wfa_df["best_bb_period"].mode().iloc[0])
    bb_dev = float(wfa_df["best_bb_dev"].mode().iloc[0])
    rsi = int(wfa_df["best_rsi"].mode().iloc[0])
    return bb_period, bb_dev, rsi


def perturbation_param_sets(
    bb_period: int, bb_dev: float, rsi_period: int
) -> list[tuple[int, float, int]]:
    """Vary one parameter at a time (±1 grid step) for stable sensitivity CV."""
    sets: list[tuple[int, float, int]] = [(bb_period, bb_dev, rsi_period)]
    for bp in _grid_neighbors(bb_period, BB_PERIOD_GRID):
        if bp != bb_period:
            sets.append((bp, bb_dev, rsi_period))
    for bd in _grid_neighbors(bb_dev, BB_DEV_GRID):
        if bd != bb_dev:
            sets.append((bb_period, bd, rsi_period))
    for rp in _grid_neighbors(rsi_period, RSI_GRID):
        if rp != rsi_period:
            sets.append((bb_period, bb_dev, rp))
    return sets


def mean_oos_return_across_folds(
    df: pd.DataFrame,
    folds: list[FoldWindow],
    bb_period: int,
    bb_dev: float,
    rsi_period: int,
) -> float:
    """Mean OOS return on folds where the variant actually traded."""
    returns: list[float] = []
    for window in folds:
        oos_df = slice_with_warmup(df, window.oos_start, window.oos_end)
        if len(oos_df) < 20:
            continue
        result = run_backtest(
            oos_df,
            bb_period=bb_period,
            bb_dev=bb_dev,
            rsi_period=rsi_period,
            eval_start=window.oos_start,
        )
        if result.n_trades > 0:
            returns.append(result.return_pct)
    return float(np.mean(returns)) if returns else 0.0


def compute_sensitivity_oos_returns(
    df: pd.DataFrame,
    wfa_df: pd.DataFrame,
) -> list[float]:
    bb_period, bb_dev, rsi_period = best_params_from_wfa(wfa_df)
    folds = generate_folds(df.index)
    oos_returns: list[float] = []
    for bp, bd, rp in perturbation_param_sets(bb_period, bb_dev, rsi_period):
        oos_returns.append(
            mean_oos_return_across_folds(df, folds, bp, bd, rp)
        )
    return oos_returns


def compute_robustness(
    wfa_df: pd.DataFrame,
    wfa_efficiency: float,
    consistency: float,
    df: pd.DataFrame,
) -> RobustnessScore:
    wfa_efficiency = compute_wfa_efficiency(wfa_df)
    sub1 = max(0.0, min(25.0, wfa_efficiency * 25.0))
    sub2 = consistency * 25.0

    oos_returns = compute_sensitivity_oos_returns(df, wfa_df)
    arr = np.array(oos_returns, dtype=float)
    mean_r = float(np.mean(arr)) if len(arr) else 0.0
    std_r = float(np.std(arr, ddof=0)) if len(arr) else 0.0

    # Floor-adjusted Coefficient of Variation to prevent numerical explosion near zero mean
    cv = std_r / max(1.0, abs(mean_r))
    sub3 = max(0.0, 25.0 - cv * 25.0)

    max_oos_dd = float(wfa_df["oos_max_dd"].max()) if len(wfa_df) else 0.0
    sub4 = max(0.0, 25.0 * (1.0 - max_oos_dd / 30.0))

    total = sub1 + sub2 + sub3 + sub4

    return RobustnessScore(
        sub1_wfa_efficiency=sub1,
        sub2_consistency=sub2,
        sub3_sensitivity=sub3,
        sub4_drawdown=sub4,
        total=total,
        wfa_efficiency=wfa_efficiency,
        fraction_profitable_oos=consistency,
        sensitivity_cv=cv,
        max_oos_dd=max_oos_dd,
    )
