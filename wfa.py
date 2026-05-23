"""Walk-Forward Analysis engine (fold scheduling and grid search written from scratch)."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from tabulate import tabulate

from backtest import run_backtest
from data import get_data

PARAM_GRID = {
    "bb_period": [15, 20, 25, 30],
    "bb_dev": [1.8, 2.0, 2.2, 2.5],
    "rsi_period": [10, 14, 18],
}

BB_PERIOD_GRID = PARAM_GRID["bb_period"]
BB_DEV_GRID = PARAM_GRID["bb_dev"]
RSI_GRID = PARAM_GRID["rsi_period"]

IS_YEARS = 2
OOS_MONTHS = 6
STEP_MONTHS = 6
WARMUP_BARS = 252


@dataclass(frozen=True)
class FoldWindow:
    fold: int
    is_start: pd.Timestamp
    is_end: pd.Timestamp
    oos_start: pd.Timestamp
    oos_end: pd.Timestamp


def _add_months(ts: pd.Timestamp, months: int) -> pd.Timestamp:
    return ts + pd.DateOffset(months=months)


def _add_years(ts: pd.Timestamp, years: int) -> pd.Timestamp:
    return ts + pd.DateOffset(years=years)


def generate_folds(
    index: pd.DatetimeIndex,
    is_years: int = IS_YEARS,
    oos_months: int = OOS_MONTHS,
    step_months: int = STEP_MONTHS,
) -> list[FoldWindow]:
    """Build IS/OOS windows; advance IS start by step_months until OOS end exceeds data."""
    folds: list[FoldWindow] = []
    data_end = index.max()
    is_start = index.min()
    fold_num = 1

    while True:
        is_end = _add_years(is_start, is_years)
        oos_start = is_end
        oos_end = _add_months(oos_start, oos_months)

        if oos_end > data_end:
            break

        folds.append(
            FoldWindow(
                fold=fold_num,
                is_start=is_start,
                is_end=is_end,
                oos_start=oos_start,
                oos_end=oos_end,
            )
        )
        is_start = _add_months(is_start, step_months)
        fold_num += 1

    return folds


def slice_bars(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Half-open interval [start, end)."""
    mask = (df.index >= start) & (df.index < end)
    return df.loc[mask].copy()


def slice_with_warmup(
    df: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    warmup_bars: int = WARMUP_BARS,
) -> pd.DataFrame:
    """Include prior bars so 200-SMA and other indicators are valid from `start`."""
    pos = df.index.searchsorted(start)
    warm_pos = max(0, pos - warmup_bars)
    return slice_bars(df, df.index[warm_pos], end)


def _sharpe_score(sharpe: float | None) -> float:
    return sharpe if sharpe is not None else float("-inf")


def compute_wfa_efficiency(results_df: pd.DataFrame) -> float:
    """Mean OOS Sharpe / mean IS Sharpe with near-zero IS guard."""
    if results_df.empty:
        return 0.0

    mean_is = float(results_df["is_sharpe"].dropna().mean())
    mean_oos = float(results_df["oos_sharpe"].dropna().mean())

    if abs(mean_is) < 0.05:
        return 0.5
    return mean_oos / mean_is


def grid_search_is(is_df: pd.DataFrame) -> tuple[int, float, int, float | None]:
    """Grid on IS train slice; score blends train Sharpe + holdout Sharpe (last 25% of IS)."""
    best_bb_period, best_bb_dev, best_rsi = 20, 2.0, 14
    best_sharpe: float | None = None
    best_score = float("-inf")

    split_idx = int(len(is_df) * 0.75)
    if split_idx < 220:
        train_df = is_df
        holdout_df = None
    else:
        split_ts = is_df.index[split_idx]
        train_df = is_df.loc[is_df.index < split_ts]
        holdout_df = is_df.loc[is_df.index >= split_ts]

    for bb_p, bb_d, rsi_p in itertools.product(
        BB_PERIOD_GRID, BB_DEV_GRID, RSI_GRID
    ):
        train_result = run_backtest(train_df, bb_period=bb_p, bb_dev=bb_d, rsi_period=rsi_p)
        if train_result.n_trades < 4:
            continue

        train_sharpe = _sharpe_score(train_result.sharpe)
        if holdout_df is not None and len(holdout_df) >= 220:
            holdout_warm = slice_with_warmup(
                is_df, holdout_df.index[0], holdout_df.index[-1] + pd.Timedelta(days=1)
            )
            holdout_result = run_backtest(
                holdout_warm,
                bb_period=bb_p,
                bb_dev=bb_d,
                rsi_period=rsi_p,
                eval_start=holdout_df.index[0],
            )
            holdout_sharpe = _sharpe_score(holdout_result.sharpe)
            score = 0.4 * train_sharpe + 0.6 * holdout_sharpe
        else:
            score = train_sharpe

        if score > best_score:
            best_score = score
            best_bb_period, best_bb_dev, best_rsi = bb_p, bb_d, rsi_p
            best_sharpe = train_result.sharpe

    if best_sharpe is None:
        result = run_backtest(is_df, bb_period=20, bb_dev=2.0, rsi_period=14)
        return 20, 2.0, 14, result.sharpe

    full_result = run_backtest(is_df, bb_period=best_bb_period, bb_dev=best_bb_dev, rsi_period=best_rsi)
    return best_bb_period, best_bb_dev, best_rsi, full_result.sharpe


def run_wfa(
    symbol: str = "RELIANCE.NS",
    period_years: int = 10,
    df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, float, float]:
    """
    Run walk-forward analysis.

    Returns (results_df, wfa_efficiency, consistency).
    """
    if df is None:
        df = get_data(symbol, period_years)

    rows: list[dict] = []

    for window in generate_folds(df.index):
        is_df = slice_bars(df, window.is_start, window.is_end)
        oos_df = slice_bars(df, window.oos_start, window.oos_end)

        if len(is_df) < 220 or len(oos_df) < 20:
            continue

        best_bb_period, best_bb_dev, best_rsi, is_sharpe = grid_search_is(is_df)
        oos_with_warmup = slice_with_warmup(df, window.oos_start, window.oos_end)
        oos_result = run_backtest(
            oos_with_warmup,
            bb_period=best_bb_period,
            bb_dev=best_bb_dev,
            rsi_period=best_rsi,
            eval_start=window.oos_start,
        )

        if oos_result.n_trades == 0:
            oos_sharpe = 0.0
            oos_return = 0.0
            oos_drawdown = 0.0
        else:
            oos_sharpe = oos_result.sharpe if oos_result.sharpe is not None else 0.0
            oos_sharpe = 0.0 if (oos_sharpe is None or math.isnan(oos_sharpe)) else oos_sharpe
            oos_return = oos_result.return_pct
            oos_drawdown = oos_result.max_dd_pct

        rows.append(
            {
                "fold": window.fold,
                "is_start": window.is_start.date(),
                "is_end": window.is_end.date(),
                "oos_start": window.oos_start.date(),
                "oos_end": window.oos_end.date(),
                "best_bb_period": best_bb_period,
                "best_bb_dev": best_bb_dev,
                "best_rsi": best_rsi,
                "is_sharpe": is_sharpe if is_sharpe is not None else 0.0,
                "oos_sharpe": oos_sharpe,
                "oos_return_pct": oos_return,
                "oos_max_dd": oos_drawdown,
            }
        )

    results_df = pd.DataFrame(rows)
    wfa_efficiency = compute_wfa_efficiency(results_df)

    if len(results_df):
        consistency = (results_df["oos_return_pct"] > 0).mean()
    else:
        consistency = 0.0

    return results_df, wfa_efficiency, consistency


def _format_sharpe(val: float | None) -> str:
    return f"{val:.3f}" if val is not None and pd.notna(val) else "N/A"


def print_wfa_summary(
    results_df: pd.DataFrame,
    wfa_efficiency: float,
    consistency: float,
) -> None:
    if results_df.empty:
        print("No WFA folds produced.")
        return

    display = results_df.copy()
    display["is_sharpe"] = display["is_sharpe"].apply(_format_sharpe)
    display["oos_sharpe"] = display["oos_sharpe"].apply(_format_sharpe)
    display["oos_return_pct"] = display["oos_return_pct"].map(lambda x: f"{x:+.2f}%")
    display["oos_max_dd"] = display["oos_max_dd"].map(lambda x: f"{x:.2f}%")

    print(tabulate(display, headers="keys", tablefmt="github", showindex=False))
    print()
    print(f"WFA efficiency (mean OOS Sharpe / mean IS Sharpe): {wfa_efficiency:.3f}")
    print(f"Consistency (fraction OOS return > 0):            {consistency:.1%}")


if __name__ == "__main__":
    results, efficiency, consistency = run_wfa()
    out_path = Path(__file__).resolve().parent / "wfa_results.csv"
    results.to_csv(out_path, index=False)
    print_wfa_summary(results, efficiency, consistency)
    print(f"\nResults saved to {out_path}")
