"""Phase 4: Monte Carlo technique, covering convergence, variance reduction and monitoring bias.

Prices SPY options using today's spot, trailing-5y volatility and the T-bill rate.

Run:  .venv/bin/python scripts/phase4_mc_technique.py
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from gbm import plotstyle as ps
from gbm.calibrate import fit_gbm
from gbm.data import download_prices, download_risk_free, log_returns
from gbm.montecarlo import (bs_price, geometric_asian_call, hit_prob_down, mc_asian_call,
                            mc_european, mc_hit_prob_down)

RESULTS = Path(__file__).resolve().parents[1] / "results"
rng = np.random.default_rng(11)
prices = download_prices()
S0 = float(prices["SPY"].dropna().iloc[-1])
asof = prices.index[-1]
sigma = fit_gbm(log_returns(prices["SPY"]).loc[asof - pd.DateOffset(years=5):]).sigma
r, T = float(download_risk_free().iloc[-1]), 1.0
K = round(S0)
print(f"SPY S0={S0:.2f}, sigma={sigma:.3f}, r={r:.4f}, K={K}")

# 1. Convergence: RMSE vs N over repeated runs
Ns = np.array([500, 1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000])
true = bs_price(S0, K, T, r, sigma)
methods = [("plain", ps.BLUE), ("antithetic", ps.ORANGE), ("control", ps.AQUA)]
fig, ax = plt.subplots(figsize=(7.5, 4.5))
rmse_by = {}
for m, col in methods:
    rmse_by[m] = rmse = [np.sqrt(np.mean([(mc_european(S0, K, T, r, sigma, n, m, rng=rng)[0] - true) ** 2
                             for _ in range(40)])) for n in Ns]
    ax.loglog(Ns, rmse, "o-", color=col, label=m)
ref = rmse_by["plain"][0] * np.sqrt(Ns[0] / Ns) * 1.6
ax.loglog(Ns, ref, color="#999999", ls="--", lw=1.2, label=r"slope $-1/2$")
ax.set(title=f"SPY 1y ATM call: RMSE vs paths (40 runs each, BS = {true:.2f})",
       xlabel="number of paths N", ylabel="RMSE ($)")
ax.legend()
ps.save(fig, "p4_convergence")

# 2. Variance reduction table: SE at fixed N, and efficiency (variance x time)
N = 200_000
cases = {
    "European call ATM": (lambda m: mc_european(S0, K, T, r, sigma, N, m, rng=rng),
                          bs_price(S0, K, T, r, sigma)),
    "European call 20% OTM": (lambda m: mc_european(S0, 1.2 * S0, T, r, sigma, N, m, rng=rng),
                              bs_price(S0, 1.2 * S0, T, r, sigma)),
    "European put ATM": (lambda m: mc_european(S0, K, T, r, sigma, N, m, "put", rng=rng),
                         bs_price(S0, K, T, r, sigma, "put")),
    "Asian call ATM (monthly avg)": (lambda m: mc_asian_call(S0, K, T, r, sigma, 12, N, m, rng=rng),
                                     None),
}
rows = []
for name, (fn, ref_price) in cases.items():
    out = {}
    for m, _ in methods:
        t0 = time.perf_counter()
        est, se = fn(m)
        out[m] = (est, se, time.perf_counter() - t0)
    base_eff = out["plain"][1] ** 2 * out["plain"][2]
    rows.append({
        "option": name,
        "closed form": "—" if ref_price is None else f"{ref_price:.3f}",
        **{f"{m} price ± SE": f"{out[m][0]:.3f} ± {out[m][1]:.3f}" for m, _ in methods},
        "variance reduction (anti / CV)": f"{(out['plain'][1]/out['antithetic'][1])**2:.1f}x / "
                                          f"{(out['plain'][1]/out['control'][1])**2:.1f}x",
        "efficiency gain (anti / CV)": f"{base_eff/(out['antithetic'][1]**2*out['antithetic'][2]):.1f}x / "
                                       f"{base_eff/(out['control'][1]**2*out['control'][2]):.1f}x",
    })
tab = pd.DataFrame(rows).set_index("option")
(RESULTS / "p4_variance_reduction.md").write_text(
    f"SPY S0={S0:.2f}, K={K}, sigma={sigma:.1%}, r={r:.2%}, T=1y, N={N:,} paths\n\n" + tab.to_markdown())
print(tab.to_string())
print("geometric Asian closed form (the control):", round(geometric_asian_call(S0, K, T, r, sigma, 12), 3))

# 3. Discrete monitoring bias for the 20% drawdown probability
mu = fit_gbm(log_returns(prices["SPY"]).loc[asof - pd.DateOffset(years=5):]).mu
exact = hit_prob_down(S0, 0.8 * S0, T, mu, sigma)
ms = [4, 12, 26, 52, 126, 252, 1008]
plain = [mc_hit_prob_down(S0, 0.8 * S0, T, mu, sigma, m, 40_000, rng=rng) for m in ms]
bridge = [mc_hit_prob_down(S0, 0.8 * S0, T, mu, sigma, m, 40_000, bridge=True, rng=rng) for m in ms]
fig, ax = plt.subplots(figsize=(7.5, 4.5))
for est, col, lab in [(plain, ps.BLUE, "check grid points only"), (bridge, ps.ORANGE, "Brownian-bridge correction")]:
    e, s = np.array(est).T
    ax.errorbar(ms, e, yerr=1.96 * s, fmt="o-", color=col, capsize=0, label=lab)
ax.axhline(exact, color="#666666", ls="--", lw=1.2, label=f"exact (reflection principle) {exact:.1%}")
ax.set_xscale("log")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.set(title="P(SPY touches −20% within 1 year) vs monitoring frequency",
       xlabel="monitoring points per year", ylabel="probability")
ax.legend(loc="lower right")
ps.save(fig, "p4_barrier_bias")
