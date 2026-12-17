"""Phase 1: Brownian motion and GBM from scratch (no market data).

Run:  .venv/bin/python scripts/phase1_brownian.py
"""

import numpy as np
import matplotlib.pyplot as plt

from gbm import plotstyle as ps
from gbm.simulate import brownian_paths, coarsen, gbm_euler, gbm_exact, gbm_milstein

rng = np.random.default_rng(42)

# 1. Brownian paths and Var(W_t) = t
t, W = brownian_paths(n_paths=20_000, n_steps=500, T=1.0, rng=rng)
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
for i in range(15):
    a.plot(t, W[i], lw=0.8, color=ps.BLUE, alpha=0.45)
a.fill_between(t, -1.96 * np.sqrt(t), 1.96 * np.sqrt(t), color=ps.BLUE_RAMP[0], alpha=0.6,
               label=r"$\pm1.96\sqrt{t}$ (95% band)")
a.set(title="Brownian motion paths", xlabel="t", ylabel=r"$W_t$")
a.legend(loc="upper left")
b.plot(t, W.var(axis=0), color=ps.BLUE, label="empirical Var($W_t$), 20,000 paths")
b.plot(t, t, color=ps.ORANGE, lw=1.5, ls="--", label="theory: t")
b.set(title=r"Variance grows linearly: Var($W_t$) = t", xlabel="t", ylabel="variance")
b.legend(loc="upper left")
print("Var(W_1) empirical:", W[:, -1].var().round(4))
ps.save(fig, "p1_brownian_paths")

# 2. Quadratic variation -> T, total variation -> infinity
_, Wf = brownian_paths(n_paths=1, n_steps=2**20, T=1.0, rng=rng)
ns = 2 ** np.arange(2, 21)
qv = [np.sum(np.diff(coarsen(Wf, 2**20 // n)[0]) ** 2) for n in ns]
tv = [np.sum(np.abs(np.diff(coarsen(Wf, 2**20 // n)[0]))) for n in ns]
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
a.semilogx(ns, qv, "o-", color=ps.BLUE, base=2, label=r"$\sum (\Delta W)^2$")
a.axhline(1.0, color=ps.ORANGE, ls="--", lw=1.5, label="T = 1")
a.set(title="Quadratic variation converges to T", xlabel="number of steps", ylabel="sum")
a.legend()
b.loglog(ns, tv, "o-", color=ps.BLUE, base=2, label=r"$\sum |\Delta W|$")
b.loglog(ns, np.sqrt(2 / np.pi) * np.sqrt(ns), color=ps.ORANGE, ls="--", lw=1.5,
         base=2, label=r"$\sqrt{2n/\pi}$")
b.set(title="Total variation diverges (no derivative)",
      xlabel="number of steps", ylabel="sum")
b.legend()
print("QV at 2^20 steps:", round(qv[-1], 4))
ps.save(fig, "p1_quadratic_variation")

# 3. Strong and weak convergence of Euler and Milstein
S0, mu, sigma, T = 100.0, 0.10, 0.40, 1.0
n_fine = 2**10
_, Wc = brownian_paths(n_paths=100_000, n_steps=n_fine, T=T, rng=rng)
exact_T = gbm_exact(S0, mu, sigma, T, Wc)[:, -1]
dts, strong_e, strong_m, weak_e = [], [], [], []
for k in range(1, 9):
    Wk = coarsen(Wc, n_fine // 2**k)
    eu = gbm_euler(S0, mu, sigma, T, Wk)[:, -1]
    mi = gbm_milstein(S0, mu, sigma, T, Wk)[:, -1]
    dts.append(T / 2**k)
    strong_e.append(np.mean(np.abs(eu - exact_T)))
    strong_m.append(np.mean(np.abs(mi - exact_T)))
    # Euler's mean is known exactly: E[S_T] = S0 (1 + mu dt)^n, so the weak error needs no simulation
    weak_e.append(abs(S0 * (1 + mu * T / 2**k) ** (2**k) - S0 * np.exp(mu * T)))
dts = np.array(dts)
slope = lambda e: np.polyfit(np.log(dts), np.log(e), 1)[0]
print(f"strong order: Euler {slope(strong_e):.2f}, Milstein {slope(strong_m):.2f}; "
      f"weak order Euler {slope(weak_e):.2f}")
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.loglog(dts, strong_e, "o-", color=ps.BLUE, label=f"Euler strong error (slope {slope(strong_e):.2f})")
ax.loglog(dts, strong_m, "o-", color=ps.ORANGE, label=f"Milstein strong error (slope {slope(strong_m):.2f})")
ax.loglog(dts, weak_e, "s-", color=ps.AQUA, label=f"Euler weak error, exact (slope {slope(weak_e):.2f})")
ax.set(title="Discretisation error vs step size (100,000 paths)", xlabel="dt", ylabel="error at T")
ax.legend()
ps.save(fig, "p1_convergence")

# 4. Mean vs median: volatility drag
S0, mu, sigma, T = 100.0, 0.08, 0.50, 30.0
t, W = brownian_paths(n_paths=10_000, n_steps=360, T=T, rng=rng)
S = gbm_exact(S0, mu, sigma, T, W)
fig, ax = plt.subplots(figsize=(8, 4.5))
for i in range(60):
    ax.plot(t, S[i], lw=0.6, color=ps.BLUE_RAMP[2], alpha=0.5)
ax.plot(t, S.mean(axis=0), color=ps.BLUE, label="sample mean")
ax.plot(t, S0 * np.exp(mu * t), color=ps.BLUE, ls="--", lw=1.2, label=r"theory mean $S_0e^{\mu t}$")
ax.plot(t, np.median(S, axis=0), color=ps.ORANGE, label="sample median")
ax.plot(t, S0 * np.exp((mu - sigma**2 / 2) * t), color=ps.ORANGE, ls="--", lw=1.2,
        label=r"theory median $S_0e^{(\mu-\sigma^2/2)t}$")
ax.set_yscale("log")
ax.set(title=r"Volatility drag: $\mu$=8%, $\sigma$=50%. The mean grows, the typical path shrinks",
       xlabel="years", ylabel="price (log scale)")
ax.legend(loc="lower left")
frac_loss = np.mean(S[:, -1] < S0)
print(f"After {T:.0f}y: theory mean {S0*np.exp(mu*T):.0f}, theory median "
      f"{S0*np.exp((mu-sigma**2/2)*T):.1f}, paths below start: {frac_loss:.1%}")
ps.save(fig, "p1_mean_vs_median")
