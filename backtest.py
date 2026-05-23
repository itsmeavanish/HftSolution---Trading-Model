"""Shared Backtrader runner for backtests, WFA, and robustness."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import backtrader as bt
import numpy as np
import pandas as pd

from strategy import MeanReversionStrategy

START_CASH = 1_000_000
COMMISSION = 0.001


@dataclass
class BacktestResult:
    final_value: float
    return_pct: float
    sharpe: float | None
    max_dd_pct: float
    n_trades: int
    timereturn: dict = field(default_factory=dict)
    equity: pd.Series = field(default_factory=pd.Series)
    drawdown_pct: pd.Series = field(default_factory=pd.Series)
    trade_dates: list[pd.Timestamp] = field(default_factory=list)
    trade_prices: list[float] = field(default_factory=list)
    trade_sides: list[str] = field(default_factory=list)


def _compute_sharpe(daily_returns: np.ndarray) -> float | None:
    if len(daily_returns) < 2:
        return None
    std = np.std(daily_returns, ddof=1)
    if std == 0:
        return None
    return float(np.mean(daily_returns) / std * math.sqrt(252))


def _series_from_timereturn(
    timereturn: dict,
    start_cash: float,
    eval_start: pd.Timestamp | None = None,
) -> tuple[pd.Series, pd.Series, float, float | None]:
    if not timereturn:
        equity = pd.Series([start_cash], index=[pd.Timestamp.today()])
        return equity, pd.Series([0.0], index=equity.index), 0.0, None

    rets = pd.Series(timereturn).sort_index()
    rets.index = pd.to_datetime(rets.index)
    if eval_start is not None:
        rets = rets[rets.index >= eval_start]

    if rets.empty:
        equity = pd.Series([start_cash], index=[pd.Timestamp.today()])
        return equity, pd.Series([0.0], index=equity.index), 0.0, None

    equity = (1 + rets).cumprod() * start_cash
    peak = equity.expanding().max()
    drawdown = (equity - peak) / peak * 100

    return_pct = (equity.iloc[-1] / equity.iloc[0] - 1) * 100
    sharpe = _compute_sharpe(rets.values)
    max_dd_pct = abs(float(drawdown.min()))
    return equity, drawdown, return_pct, sharpe


def run_backtest(
    df: pd.DataFrame,
    bb_period: int = 20,
    bb_dev: float = 2.0,
    rsi_period: int = 14,
    eval_start: pd.Timestamp | None = None,
    start_cash: float = START_CASH,
) -> BacktestResult:
    cerebro = bt.Cerebro(stdstats=False)
    cerebro.broker.setcash(start_cash)
    cerebro.broker.setcommission(commission=COMMISSION)

    data = bt.feeds.PandasData(
        dataname=df,
        datetime=None,
        open="Open",
        high="High",
        low="Low",
        close="Close",
        volume="Volume",
        openinterest=-1,
    )
    cerebro.adddata(data)
    cerebro.addstrategy(
        MeanReversionStrategy,
        bb_period=bb_period,
        bb_dev=bb_dev,
        rsi_period=rsi_period,
    )
    cerebro.addanalyzer(
        bt.analyzers.SharpeRatio,
        _name="sharpe",
        timeframe=bt.TimeFrame.Days,
        annualize=True,
        riskfreerate=0.0,
    )
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")
    cerebro.addanalyzer(bt.analyzers.TimeReturn, _name="timereturn")
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="trades")
    cerebro.addanalyzer(bt.analyzers.Transactions, _name="txn")

    results = cerebro.run()
    strat = results[0]

    timereturn = strat.analyzers.timereturn.get_analysis()
    equity, drawdown, return_pct, sharpe_ts = _series_from_timereturn(
        timereturn, start_cash, eval_start
    )

    if eval_start is None:
        final_value = cerebro.broker.getvalue()
        return_pct = (final_value / start_cash - 1) * 100
        sharpe = strat.analyzers.sharpe.get_analysis().get("sharperatio")
        max_dd_pct = strat.analyzers.drawdown.get_analysis()["max"]["drawdown"]
    else:
        final_value = float(equity.iloc[-1]) if len(equity) else start_cash
        sharpe = sharpe_ts
        max_dd_pct = abs(float(drawdown.min())) if len(drawdown) else 0.0

    trade_analysis = strat.analyzers.trades.get_analysis()
    n_trades = trade_analysis.get("total", {}).get("closed", 0)

    trade_dates: list[pd.Timestamp] = []
    trade_prices: list[float] = []
    trade_sides: list[str] = []
    for dt, entries in strat.analyzers.txn.get_analysis().items():
        for entry in entries:
            size, price = entry[0], entry[1]
            if size == 0:
                continue
            trade_dates.append(pd.Timestamp(dt))
            trade_prices.append(float(price))
            trade_sides.append("buy" if size > 0 else "sell")

    return BacktestResult(
        final_value=final_value,
        return_pct=return_pct,
        sharpe=sharpe,
        max_dd_pct=max_dd_pct,
        n_trades=n_trades,
        timereturn=timereturn,
        equity=equity,
        drawdown_pct=drawdown,
        trade_dates=trade_dates,
        trade_prices=trade_prices,
        trade_sides=trade_sides,
    )
