"""Bollinger Band mean-reversion with trend filter and ATR risk management."""

import backtrader as bt


class MeanReversionStrategy(bt.Strategy):
    params = (
        ("bb_period", 20),
        ("bb_dev", 2.0),
        ("rsi_period", 14),
        ("atr_period", 14),
        ("sma_period", 200),
        ("atr_stop_mult", 1.5),
        ("time_stop_bars", 20),
    )

    def __init__(self):
        self.bb = bt.indicators.BollingerBands(
            self.data.close, period=self.p.bb_period, devfactor=self.p.bb_dev
        )
        self.rsi = bt.indicators.RSI(self.data.close, period=self.p.rsi_period)
        self.atr = bt.indicators.ATR(self.data, period=self.p.atr_period)
        self.sma200 = bt.indicators.SMA(self.data.close, period=self.p.sma_period)

        self.entry_price = None
        self.stop_price = None
        self.bars_in_trade = 0

    def next(self):
        if self.position:
            self.bars_in_trade += 1

            if self.data.close[0] >= self.bb.mid[0]:
                self.close()
                self.entry_price = None
                self.stop_price = None
                self.bars_in_trade = 0
                return

            if self.stop_price and self.data.close[0] < self.stop_price:
                self.close()
                self.entry_price = None
                self.stop_price = None
                self.bars_in_trade = 0
                return

            if self.bars_in_trade >= self.p.time_stop_bars:
                self.close()
                self.entry_price = None
                self.stop_price = None
                self.bars_in_trade = 0
                return
        else:
            below_lower = self.data.close[0] <= self.bb.bot[0] * 1.005
            rsi_oversold = self.rsi[0] < 48
            uptrend = self.data.close[0] > self.sma200[0]

            if below_lower and rsi_oversold and uptrend:
                stop_dist = self.p.atr_stop_mult * self.atr[0]
                if stop_dist <= 0:
                    return
                size = max(1, int((self.broker.getvalue() * 0.01) / stop_dist))
                self.buy(size=size)
                self.entry_price = self.data.close[0]
                self.stop_price = self.entry_price - stop_dist
                self.bars_in_trade = 0
