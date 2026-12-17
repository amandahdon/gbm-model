"""Phase 3: Monte Carlo forecasts from GBM calibrated on the trailing 5 years.

Forecast targets: 1-year price distribution (fan chart), probability of finishing up,
probability of a 20% drawdown from today within a year, and 10-day 99% VaR / ES.
The VaR and ES figures are then compared with what history actually delivered.

Run:  .venv/bin/python scripts/phase3_forecasts.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from gbm import plotstyle as ps
from gbm.calibrate import fit_gbm, periods_per_year
from gbm.data import ALL_TICKERS, download_prices, download_risk_free, log_returns
from gbm.montecarlo import empirical_var_es, gbm_var_es, hit_prob_down, mc_hit_prob_down
from gbm.simulate import brownian_paths, gbm_exact

RESULTS = Path(__file__).resolve().parents[1] / "results"
rng = np.random.default_rng(2026)
prices = download_prices()
rets = log_returns(prices)
rf = float(download_risk_free().iloc[-1])
asof = prices.index[-1]
window = asof - pd.DateOffset(years=5)


# 1. Fan charts for SPY and NVDA
def fan(ax, tkr):
    ppy = periods_per_year(tkr)
    p = prices[tkr].dropna()
    fit = fit_gbm(rets[tkr].loc[window:], ppy)
    S0, steps = p.iloc[-1], ppy
    t, W = brownian_paths(20_000, steps, 1.0, rng)
    S = gbm_exact(S0, fit.mu, fit.sigma, 1.0, W)
    dates = pd.date_range(asof, periods=steps + 1, freq="B" if ppy == 252 else "D")
    hist = p.loc[asof - pd.DateOffset(years=3):]
    ax.plot(hist.index, hist, color=ps.TEXT, lw=1.2, label="history")
    bands = [(5, 95, ps.BLUE_RAMP[0]), (25, 75, ps.BLUE_RAMP[2])]
    for lo, hi, col in bands:
        ax.fill_between(dates, np.percentile(S, lo, 0), np.percentile(S, hi, 0), color=col,
                        lw=0, label=f"{lo}–{hi}% band")
    ax.plot(dates, np.median(S, 0), color=ps.BLUE, label=f"median (μ̂={fit.mu:.0%})")
    ax.plot(dates, S0 * np.exp((rf - fit.sigma**2 / 2) * t), color=ps.ORANGE, ls="--", lw=1.5,
            label=f"median if μ = r ({rf:.1%})")
    ax.set(title=f"{tkr}: 1-year GBM forecast (σ̂={fit.sigma:.0%}, trailing 5y)", ylabel="price")
    ax.legend(loc="upper left")


fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for ax, tkr in zip(axes, ["SPY", "NVDA"]):
    fan(ax, tkr)
fig.autofmt_xdate()
ps.save(fig, "p3_fan_charts")

# 2. Probability and risk table for every asset
rows = {}
for tkr in ALL_TICKERS:
    ppy = periods_per_year(tkr)
    r5 = rets[tkr].loc[window:].dropna()
    fit = fit_gbm(r5, ppy)
    nu = fit.mu - fit.sigma**2 / 2
    from scipy.stats import norm
    p_up = norm.cdf(nu / fit.sigma)  # P(S_1 > S_0)
    p_dd = hit_prob_down(1.0, 0.8, 1.0, fit.mu, fit.sigma)
    p_dd_mc, _ = mc_hit_prob_down(1.0, 0.8, 1.0, fit.mu, fit.sigma, m=ppy, n=20_000,
                                  bridge=True, rng=rng)
    h = 10
    gv, ge = gbm_var_es(fit.mu, fit.sigma, h / ppy, 0.99)
    r10 = np.exp(np.log(prices[tkr].dropna().loc[window:]).diff(h).dropna()) - 1
    hv, he = empirical_var_es(r10.to_numpy(), 0.99)
    rows[tkr] = {"sigma": fit.sigma, "mu": fit.mu, "P(up in 1y)": p_up,
                 "P(-20% touch in 1y)": p_dd, "same, MC+bridge": p_dd_mc,
                 "10d 99% VaR GBM": gv, "10d 99% VaR hist": hv,
                 "10d 99% ES GBM": ge, "10d 99% ES hist": he}
tab = pd.DataFrame(rows).T
tab.to_csv(RESULTS / "p3_forecasts.csv")
(RESULTS / "p3_forecasts.md").write_text(tab.map("{:.1%}".format).to_markdown())
print(f"as of {asof.date()}, rf={rf:.2%}")
print(tab.map("{:.1%}".format).to_string())

# 3. GBM vs historical tail risk
fig, ax = plt.subplots(figsize=(10, 4.2))
x = np.arange(len(tab))
w = 0.38
ax.bar(x - w / 2 - 0.01, tab["10d 99% ES GBM"], w, color=ps.BLUE, label="GBM (normal) ES")
ax.bar(x + w / 2 + 0.01, tab["10d 99% ES hist"], w, color=ps.ORANGE, label="historical ES")
ax.set_xticks(x, tab.index)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.set(title="10-day 99% Expected Shortfall: GBM vs the last 5 years",
       ylabel="expected loss in worst 1%")
ax.legend(loc="upper left")
ps.save(fig, "p3_es_comparison")
