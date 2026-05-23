"""OHLCV download and local cache."""

from pathlib import Path

import pandas as pd
import yfinance as yf

DATA_DIR = Path(__file__).resolve().parent / "data"


def get_data(symbol: str, period_years: int) -> pd.DataFrame:
    """Download OHLCV from yfinance, cache locally, return DataFrame with DatetimeIndex."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = DATA_DIR / f"{symbol}_{period_years}y.csv"

    if cache_path.exists():
        df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        df.index = pd.to_datetime(df.index)
        return df

    ticker = yf.Ticker(symbol)
    df = ticker.history(period=f"{period_years}y", auto_adjust=True)

    if df.empty:
        raise ValueError(f"No data returned for {symbol} over {period_years}y")

    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)

    df.to_csv(cache_path)
    return df
