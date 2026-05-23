"""Entry point — full backtest, WFA, robustness, and charts."""

from pathlib import Path

from tabulate import tabulate

from backtest import START_CASH, run_backtest
from data import get_data
from plots import (
    build_oos_sharpe_heatmap,
    plot_drawdown,
    plot_equity_curve,
    plot_parameter_heatmap,
    plot_wfa_summary,
)
from robustness import best_params_from_wfa, compute_robustness
from wfa import run_wfa

SYMBOL = "RELIANCE.NS"
PERIOD_YEARS = 10

BB_PERIOD_DEFAULT = 20
BB_DEV_DEFAULT = 2.0
RSI_PERIOD_DEFAULT = 14


def print_results_summary(
    bt_result,
    wfa_df,
    wfa_efficiency: float,
    consistency: float,
    robustness,
) -> None:
    sharpe_str = (
        f"{bt_result.sharpe:.3f}" if bt_result.sharpe is not None else "N/A"
    )

    rows = [
        ["Backtest total return %", f"{bt_result.return_pct:+.2f}"],
        ["Backtest max drawdown %", f"{bt_result.max_dd_pct:.2f}"],
        ["Backtest number of trades", str(bt_result.n_trades)],
        ["Backtest Sharpe ratio", sharpe_str],
        ["Backtest final value (INR)", f"{bt_result.final_value:,.2f}"],
        ["", ""],
        ["WFA folds", str(len(wfa_df))],
        ["WFA efficiency", f"{wfa_efficiency:.3f}"],
        ["WFA consistency (profitable OOS)", f"{consistency:.1%}"],
        ["", ""],
        ["Robustness Sub1 - WFA Efficiency (0-25)", f"{robustness.sub1_wfa_efficiency:.2f}"],
        ["Robustness Sub2 - Consistency (0-25)", f"{robustness.sub2_consistency:.2f}"],
        ["Robustness Sub3 - Param Sensitivity (0-25)", f"{robustness.sub3_sensitivity:.2f}"],
        ["Robustness Sub4 - Drawdown Control (0-25)", f"{robustness.sub4_drawdown:.2f}"],
        ["Robustness TOTAL (0-100)", f"{robustness.total:.2f}"],
        ["Robustness target (>75)", "PASS" if robustness.total > 75 else "FAIL"],
        ["Sensitivity CV (std/mean OOS returns)", f"{robustness.sensitivity_cv:.3f}"],
        ["Max OOS drawdown %", f"{robustness.max_oos_dd:.2f}"],
    ]

    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(tabulate(rows, headers=["Metric", "Value"], tablefmt="github"))
    print("=" * 60 + "\n")


def main() -> None:
    root = Path(__file__).resolve().parent
    print(f"Loading {SYMBOL} ({PERIOD_YEARS}y)...")
    df = get_data(SYMBOL, PERIOD_YEARS)

    print("Running full-period backtest...")
    bt_result = run_backtest(
        df,
        bb_period=BB_PERIOD_DEFAULT,
        bb_dev=BB_DEV_DEFAULT,
        rsi_period=RSI_PERIOD_DEFAULT,
    )

    print("Running walk-forward analysis (this may take several minutes)...")
    wfa_df, wfa_efficiency, consistency = run_wfa(symbol=SYMBOL, period_years=PERIOD_YEARS, df=df)
    wfa_df.to_csv(root / "wfa_results.csv", index=False)

    print("Computing robustness score...")
    robustness = compute_robustness(wfa_df, wfa_efficiency, consistency, df)

    print_results_summary(
        bt_result, wfa_df, wfa_efficiency, consistency, robustness
    )

    print("Generating charts...")
    plot_equity_curve(bt_result, root / "equity_curve.png", START_CASH)
    plot_drawdown(bt_result, root / "drawdown.png")
    plot_wfa_summary(wfa_df, root / "wfa_summary.png")

    _, _, best_rsi = best_params_from_wfa(wfa_df)
    print(
        f"Building parameter heatmap (bb_period x bb_dev, rsi={best_rsi}) "
        f"across {len(wfa_df)} OOS folds..."
    )
    heatmap = build_oos_sharpe_heatmap(df, rsi_period=best_rsi)
    plot_parameter_heatmap(heatmap, root / "parameter_heatmap.png", best_rsi)

    for name in (
        "equity_curve.png",
        "drawdown.png",
        "wfa_summary.png",
        "parameter_heatmap.png",
    ):
        print(f"  Saved {name}")


if __name__ == "__main__":
    main()
