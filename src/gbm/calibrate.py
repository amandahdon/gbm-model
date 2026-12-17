r"""Calibrate GBM to price data and test its assumptions.

Under GBM, daily log returns r_i ~ N((mu - sigma^2/2) dt, sigma^2 dt), i.i.d.
The MLE is therefore just the sample mean m and the (ddof=0) variance s^2 of the returns:

    sigma_hat^2 = s^2 / dt,     mu_hat = m / dt + sigma_hat^2 / 2

Standard errors (annualised, with T = n dt years of data):

    se(mu_hat)    ~ sigma / sqrt(T)       shrinks only with more *calendar time*
    se(sigma_hat) ~ sigma / sqrt(2 n)     shrinks with more *observations*

This asymmetry is the key point: sampling more often pins down volatility but does
nothing for the drift.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox


def periods_per_year(ticker: str) -> int:
    """Crypto trades every day; everything else follows the ~252-day equity calendar."""
    return 365 if ticker.endswith("-USD") else 252


@dataclass
class GBMFit:
    mu: float
    sigma: float
    se_mu: float
    se_sigma: float
    n: int
    years: float

    def mu_ci(self, z: float = 1.96) -> tuple[float, float]:
        return self.mu - z * self.se_mu, self.mu + z * self.se_mu


def fit_gbm(returns: pd.Series | np.ndarray, ppy: int = 252) -> GBMFit:
    r = np.asarray(pd.Series(returns).dropna(), dtype=float)
    n, dt = r.size, 1.0 / ppy
    sigma = np.sqrt(r.var() / dt)
    mu = r.mean() / dt + 0.5 * sigma**2
    years = n * dt
    return GBMFit(mu=mu, sigma=sigma, se_mu=sigma / np.sqrt(years),
                  se_sigma=sigma / np.sqrt(2 * n), n=n, years=years)


def assumption_tests(returns: pd.Series, ppy: int = 252, lags: int = 10) -> dict:
    """GBM says returns are i.i.d. normal. Test normality, independence and clustering."""
    r = pd.Series(returns).dropna()
    z = (r - r.mean()) / r.std()
    jb = stats.jarque_bera(r)
    lb_r = acorr_ljungbox(r, lags=[lags])["lb_pvalue"].iloc[0]
    lb_r2 = acorr_ljungbox(r**2, lags=[lags])["lb_pvalue"].iloc[0]
    n4 = int((z.abs() > 4).sum())
    return {
        "skew": float(stats.skew(r)),
        "excess_kurtosis": float(stats.kurtosis(r)),
        "jarque_bera_p": float(jb.pvalue),
        "ljung_box_returns_p": float(lb_r),
        "ljung_box_squared_p": float(lb_r2),
        "days_beyond_4sd": n4,
        "expected_beyond_4sd": float(len(r) * 2 * stats.norm.sf(4)),
    }


def summary_table(returns: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for tkr in returns.columns:
        ppy = periods_per_year(tkr)
        fit = fit_gbm(returns[tkr], ppy)
        lo, hi = fit.mu_ci()
        rows[tkr] = {**asdict(fit), "mu_ci_lo": lo, "mu_ci_hi": hi,
                     **assumption_tests(returns[tkr], ppy)}
    return pd.DataFrame(rows).T
