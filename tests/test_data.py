import numpy as np
import pandas as pd

from gbm.data import log_returns


def test_log_returns_ignore_other_tickers_weekend_rows():
    # Fri, Sat, Sun, Mon: equity has no weekend prices, crypto does
    idx = pd.to_datetime(["2024-01-05", "2024-01-06", "2024-01-07", "2024-01-08"])
    prices = pd.DataFrame(
        {"EQ": [100.0, np.nan, np.nan, 110.0], "BTC": [1.0, 2.0, 4.0, 8.0]}, index=idx
    )
    r = log_returns(prices)
    assert np.isclose(r.loc["2024-01-08", "EQ"], np.log(1.1))  # Monday uses Friday close
    assert r["EQ"].count() == 1
    assert np.allclose(r["BTC"].dropna(), np.log(2.0))
    assert r["BTC"].count() == 3
