"""Phase 2: calibrate GBM to 13 assets and test its assumptions.

Run:  .venv/bin/python scripts/phase2_calibration.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.tsa.stattools import acf

from gbm import plotstyle as ps
from gbm.calibrate import fit_gbm, summary_table
from gbm.data import ALL_TICKERS, download_prices, log_returns

RESULTS = Path(__file__).resolve().parents[1] / "results"
RESULTS.mkdir(exist_ok=True)

prices = download_prices()
rets = log_returns(prices)
spy = rets["SPY"].dropna()

# Table over all assets
tab = summary_table(rets)
tab.to_csv(RESULTS / "p2_calibration.csv")
show = pd.DataFrame({
    "mu": tab["mu"].map("{:.1%}".format),
    "mu 95% CI": [f"[{lo:.1%}, {hi:.1%}]" for lo, hi in zip(tab["mu_ci_lo"], tab["mu_ci_hi"])],
    "sigma": [f"{s:.1%} ± {e:.1%}" for s, e in zip(tab["sigma"], tab["se_sigma"])],
    "skew": tab["skew"].map("{:.2f}".format),
    "excess kurt": tab["excess_kurtosis"].map("{:.1f}".format),
    "days >4sd (normal expects)": [f"{int(a)} ({b:.1f})" for a, b in
                                   zip(tab["days_beyond_4sd"], tab["expected_beyond_4sd"])],
    "LB p (r)": tab["ljung_box_returns_p"].map("{:.3f}".format),
    "LB p (r²)": tab["ljung_box_squared_p"].map("{:.0e}".format),
})
(RESULTS / "p2_calibration.md").write_text(show.to_markdown())
print(show.to_string())

# 1. SPY price and returns: volatility clustering is visible by eye
fig, (a, b) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True, height_ratios=[1, 1])
a.plot(prices["SPY"].dropna(), color=ps.BLUE, lw=1.2)
a.set(yscale="log", title="SPY adjusted close (log scale)", ylabel="price")
b.plot(spy.index, spy, color=ps.BLUE, lw=0.5)
b.set(title="SPY daily log returns: calm and turbulent periods cluster", ylabel="log return")
ps.save(fig, "p2_spy_returns")

# 2. Distribution: histogram on a log density axis + QQ plot
fit = fit_gbm(spy)
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
bins = np.linspace(spy.min(), spy.max(), 160)
a.hist(spy, bins=bins, density=True, color=ps.BLUE, alpha=0.85, label="SPY daily log returns")
x = np.linspace(spy.min(), spy.max(), 600)
a.plot(x, stats.norm.pdf(x, spy.mean(), spy.std()), color=ps.ORANGE, label="fitted normal (GBM)")
a.set(yscale="log", ylim=(1e-3, None), title="Fat tails: a log density axis exposes them",
      xlabel="daily log return", ylabel="density (log)")
a.legend()
z = np.sort(((spy - spy.mean()) / spy.std()).to_numpy())
q = stats.norm.ppf((np.arange(1, z.size + 1) - 0.5) / z.size)
b.plot(q, z, "o", ms=2.5, color=ps.BLUE, label="SPY")
b.plot([-5, 5], [-5, 5], color=ps.ORANGE, lw=1.5, ls="--", label="normal")
b.set(title="QQ plot vs normal", xlabel="normal quantile", ylabel="standardised return quantile")
b.legend(loc="upper left")
ps.save(fig, "p2_spy_distribution")

# 3. ACF of returns vs squared returns
L = 40
ac_r, ac_r2 = acf(spy, nlags=L)[1:], acf(spy**2, nlags=L)[1:]
band = 1.96 / np.sqrt(spy.size)
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, ac, title in [(a, ac_r, "SPY returns: close to zero"),
                      (b, ac_r2, "SPY squared returns: persistent")]:
    ax.bar(range(1, L + 1), ac, color=ps.BLUE, width=0.7, zorder=3)
    ax.axhspan(-band, band, color=ps.BLUE_RAMP[0], alpha=0.8, zorder=1, label="95% band under i.i.d.")
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set(title=title, xlabel="lag (days)")
a.set_ylabel("autocorrelation")
a.legend(loc="upper right")
ps.save(fig, "p2_spy_acf")

# 4. Rolling volatility: GBM's constant sigma vs reality
fig, ax = plt.subplots(figsize=(10, 4))
for tkr, col in [("SPY", ps.BLUE), ("NVDA", ps.ORANGE), ("TLT", ps.AQUA)]:
    r = rets[tkr].dropna()
    vol = r.rolling(63).std() * np.sqrt(252)
    ax.plot(vol, color=col, lw=1.1, label=tkr)
    ax.axhline(fit_gbm(r).sigma, color=col, lw=1, ls="--")
ax.set(title="Rolling 3-month volatility (dashed: full-sample constant sigma)",
       ylabel="annualised volatility")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.legend(loc="upper left")
ps.save(fig, "p2_rolling_vol")

# 5. Drift is barely identified: mu CIs vs sigma
order = tab["sigma"].astype(float).sort_values().index
fig, ax = plt.subplots(figsize=(9, 4.5))
yy = np.arange(len(order))
ax.errorbar(tab.loc[order, "mu"].astype(float), yy,
            xerr=1.96 * tab.loc[order, "se_mu"].astype(float),
            fmt="o", color=ps.BLUE, ecolor=ps.BLUE_RAMP[2], elinewidth=3, capsize=0,
            label=r"$\hat\mu$ with 95% CI")
ax.axvline(0, color="#999999", lw=0.8)
ax.set_yticks(yy, [f"{t}  (σ={tab.loc[t, 'sigma']:.0%}, {tab.loc[t, 'years']:.0f}y)" for t in order])
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.set(title="Drift estimates are wide even with 12–22 years of data", xlabel="annual drift μ")
ax.legend(loc="lower right")
ps.save(fig, "p2_drift_uncertainty")
