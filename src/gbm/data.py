"""Download and cache daily price data for the GBM study.

Prices come from Yahoo Finance via yfinance (adjusted for splits and dividends).
The risk-free rate is the 3-month T-bill (FRED series DTB3), used for risk-neutral pricing.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"

# Grouped so results can be compared across asset types.
TICKERS: dict[str, list[str]] = {
    "index": ["SPY", "QQQ", "IWM"],
    "stock": ["AAPL", "MSFT", "NVDA", "JPM", "XOM", "JNJ", "TSLA"],
    "other": ["GLD", "TLT", "BTC-USD"],
}
ALL_TICKERS = [t for group in TICKERS.values() for t in group]
START = "2005-01-01"


def download_prices(
    tickers: list[str] | None = None, start: str = START, refresh: bool = False
) -> pd.DataFrame:
    """Adjusted close prices, one column per ticker, cached to data/raw/prices.csv."""
    tickers = tickers or ALL_TICKERS
    cache = DATA_DIR / "prices.csv"
    if cache.exists() and not refresh:
        prices = pd.read_csv(cache, index_col=0, parse_dates=True)
        if set(tickers) <= set(prices.columns):
            return prices[tickers]

    import yfinance as yf

    raw = yf.download(tickers, start=start, auto_adjust=True, progress=False)
    prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    prices = prices.sort_index()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    prices.to_csv(cache)
    return prices[tickers]


def download_risk_free(start: str = START, refresh: bool = False) -> pd.Series:
    """3-month T-bill rate from FRED as an annualised decimal (e.g. 0.05)."""
    cache = DATA_DIR / "dtb3.csv"
    if cache.exists() and not refresh:
        return pd.read_csv(cache, index_col=0, parse_dates=True).iloc[:, 0]

    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3"
    rf = pd.read_csv(url, index_col=0, parse_dates=True, na_values=".").iloc[:, 0]
    rf = (rf.loc[start:] / 100.0).ffill().rename("rf")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rf.to_csv(cache)
    return rf


def log_returns(prices: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Daily log returns, computed per ticker over that ticker's own trading days.

    BTC trades 7 days a week, so the combined table has weekend rows where equities
    are NaN. Diffing the whole frame would turn every Monday equity return into NaN,
    so each column is diffed after dropping its missing rows.
    """
    if isinstance(prices, pd.Series):
        return np.log(prices.dropna()).diff().dropna()
    return pd.DataFrame({c: log_returns(prices[c]) for c in prices.columns})


if __name__ == "__main__":
    p = download_prices(refresh=True)
    rf = download_risk_free(refresh=True)
    summary = pd.DataFrame(
        {"first": p.apply(lambda s: s.first_valid_index().date()),
         "last": p.apply(lambda s: s.last_valid_index().date()),
         "n_obs": p.count()}
    )
    print(summary)
    print(f"\nrisk-free: {rf.index[0].date()} -> {rf.index[-1].date()}, latest {rf.iloc[-1]:.4f}")
