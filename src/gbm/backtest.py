r"""Rolling out-of-sample backtest built on PIT values.

For a forecast CDF F and realised return y, the PIT is u = F(y). If the forecasts
are calibrated, u ~ Uniform(0, 1). Everything we score derives from u:

- 99% VaR breach  <=>  u < 0.01      (Kupiec unconditional coverage, Christoffersen
                                       independence of breaches)
- 90% interval miss <=> u < 0.05 or u > 0.95
- overall shape: histogram of u, Kolmogorov–Smirnov distance from uniform
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .models import GARCHModel, GBMModel, MertonModel, bootstrap_cdf, ewma_variance, normal_cdf

MODELS = ["GBM", "EWMA", "GARCH-t", "Merton", "Bootstrap"]


def run_backtest(r: np.ndarray, window: int = 756, refit: int = 63, h_long: int = 10,
                 n_sim: int = 2000, seed: int = 0) -> dict[int, pd.DataFrame]:
    """PIT values per model: {1: daily origins, h_long: non-overlapping origins,
    "var99": the daily 99% VaR return quantile for the closed-form models}."""
    rng = np.random.default_rng(seed)
    n = r.size
    ewma = ewma_variance(r, init=r[:window].var())
    out1, outh, outv = [], [], []
    gbm = garch = merton = None
    g_var = None
    for t in range(window, n):
        if (t - window) % refit == 0:
            win = r[t - window:t]
            gbm, garch, merton = GBMModel.fit(win), GARCHModel.fit(win), MertonModel.fit(win)
            g_var = garch.next_var(garch.last_var, garch.last_resid)
        win = r[t - window:t]
        y = r[t]
        out1.append({
            "t": t,
            "GBM": gbm.cdf(y),
            "EWMA": normal_cdf(y, ewma[t]),
            "GARCH-t": garch.cdf1(y, g_var),
            "Merton": float(merton.cdf(y)),
            "Bootstrap": bootstrap_cdf(win, y),
        })
        outv.append({"t": t, "GBM": float(gbm.ppf(0.01)),
                     "EWMA": float(np.sqrt(ewma[t]) * -2.326347874),
                     "GARCH-t": float(garch.ppf1(0.01, g_var))})
        if (t - window) % h_long == 0 and t + h_long <= n:
            yh = r[t:t + h_long].sum()
            sims = garch.simulate_h(g_var, h_long, n_sim, rng)
            outh.append({
                "t": t,
                "GBM": gbm.cdf(yh, h_long),
                "EWMA": normal_cdf(yh, ewma[t], h_long),
                "GARCH-t": float(np.mean(sims <= yh)),
                "Merton": float(merton.cdf(yh, h_long)),
                "Bootstrap": bootstrap_cdf(win, yh, h_long),
            })
        g_var = garch.next_var(g_var, y * garch.scale - garch.mu)  # roll GARCH state forward
    return {1: pd.DataFrame(out1).set_index("t"), h_long: pd.DataFrame(outh).set_index("t"),
            "var99": pd.DataFrame(outv).set_index("t")}


# Coverage tests
def kupiec_pvalue(hits: np.ndarray, p: float) -> float:
    """Kupiec (1995) proportion-of-failures LR test, chi2(1)."""
    n, x = hits.size, int(hits.sum())
    phat = x / n

    ll0 = (n - x) * np.log(1 - p) + x * np.log(p)
    ll1 = ((n - x) * np.log(1 - phat) if x < n else 0.0) + (x * np.log(phat) if x > 0 else 0.0)
    return float(stats.chi2.sf(max(-2 * (ll0 - ll1), 0.0), 1))


def christoffersen_pvalue(hits: np.ndarray) -> float:
    """Christoffersen (1998) independence LR test: are breaches clustered? chi2(1)."""
    h = hits.astype(int)
    a, b = h[:-1], h[1:]
    n00, n01 = np.sum((a == 0) & (b == 0)), np.sum((a == 0) & (b == 1))
    n10, n11 = np.sum((a == 1) & (b == 0)), np.sum((a == 1) & (b == 1))
    if n01 + n11 == 0 or n10 + n11 == 0:
        return float("nan")
    p01, p11 = n01 / (n00 + n01), n11 / (n10 + n11) if (n10 + n11) else 0.0
    p = (n01 + n11) / (n00 + n01 + n10 + n11)

    def ll(k, q):
        return k * np.log(q) if k > 0 else 0.0

    l0 = ll(n00 + n10, 1 - p) + ll(n01 + n11, p)
    l1 = ll(n00, 1 - p01) + ll(n01, p01) + ll(n10, 1 - p11) + ll(n11, p11)
    return float(stats.chi2.sf(-2 * (l0 - l1), 1))


def score(pit: pd.DataFrame, independence: bool = True) -> pd.DataFrame:
    rows = {}
    for m in pit.columns:
        u = pit[m].to_numpy()
        hit99, hit95 = u < 0.01, u < 0.05
        rows[m] = {
            "n": u.size,
            "breach 99% VaR": hit99.mean(),
            "Kupiec p (99%)": kupiec_pvalue(hit99, 0.01),
            "breach 95% VaR": hit95.mean(),
            "Kupiec p (95%)": kupiec_pvalue(hit95, 0.05),
            "Christoffersen p (99%)": christoffersen_pvalue(hit99) if independence else np.nan,
            "90% interval coverage": np.mean((u >= 0.05) & (u <= 0.95)),
            "KS distance": stats.kstest(u, "uniform").statistic,
        }
    return pd.DataFrame(rows).T
