r"""Forecasting models for h-day log returns, to be compared against plain GBM.

Every model is fitted on a trailing window of daily log returns, and each provides
``cdf(x, h)``: the forecast probability that the next h-day log return is <= x.
The backtest only needs the CDF at the realised value (the PIT), because every
calibration statistic (VaR breaches, interval coverage, uniformity) follows from it.

Models
------
GBM        constant sigma: N((mu - sigma^2/2) h, sigma^2 h)             [daily units]
EWMA       RiskMetrics: sigma_t^2 = lam sigma_{t-1}^2 + (1-lam) r_{t-1}^2, normal,
           square-root-of-time for h days
GARCH-t    GARCH(1,1) with Student-t innovations (arch package). h=1 is closed form;
           h>1 is simulated forward from today's conditional variance
Merton     jump-diffusion: Poisson(lam) jumps of size N(mu_J, sigma_J^2) on top of a
           diffusion. The h-day law is an exact Poisson mixture of normals. Fitted by MLE
Bootstrap  historical simulation: the empirical distribution of the window's
           (overlapping) h-day returns. Makes no distributional assumption
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from arch import arch_model
from scipy import optimize, stats

EWMA_LAMBDA = 0.94


# GBM
@dataclass
class GBMModel:
    drift: float   # mean daily log return  (= (mu - sigma^2/2) dt)
    sigma: float   # daily sd

    @classmethod
    def fit(cls, r: np.ndarray) -> "GBMModel":
        return cls(r.mean(), r.std())

    def cdf(self, x, h: int = 1):
        return stats.norm.cdf(x, self.drift * h, self.sigma * np.sqrt(h))

    def ppf(self, p, h: int = 1):
        return stats.norm.ppf(p, self.drift * h, self.sigma * np.sqrt(h))


# EWMA (state updated daily by the backtest)
def ewma_variance(r: np.ndarray, lam: float = EWMA_LAMBDA, init: float | None = None) -> np.ndarray:
    """sigma^2_t forecast for day t using r[:t]. Element 0 is ``init``."""
    v = np.empty(r.size + 1)
    v[0] = r.var() if init is None else init
    for t in range(r.size):
        v[t + 1] = lam * v[t] + (1 - lam) * r[t] ** 2
    return v


def normal_cdf(x, var_daily: float, h: int = 1):
    return stats.norm.cdf(x, 0.0, np.sqrt(var_daily * h))


# GARCH(1,1)-t
@dataclass
class GARCHModel:
    mu: float
    omega: float
    alpha: float
    beta: float
    nu: float
    last_var: float     # sigma^2 on the window's final day
    last_resid: float   # r - mu on the window's final day
    scale: float = 100.0  # arch is fitted on returns x 100 for numerical stability

    @classmethod
    def fit(cls, r: np.ndarray) -> "GARCHModel":
        res = arch_model(r * 100, mean="Constant", vol="GARCH", p=1, q=1, dist="t").fit(
            disp="off", show_warning=False)
        p = res.params
        return cls(p["mu"], p["omega"], p["alpha[1]"], p["beta[1]"], p["nu"],
                   float(res.conditional_volatility[-1] ** 2), float(res.resid[-1]))

    def next_var(self, var: float, resid: float) -> float:
        return self.omega + self.alpha * resid**2 + self.beta * var

    def _std_t(self):
        # arch's Student-t is standardised to unit variance
        return np.sqrt((self.nu - 2) / self.nu)

    def cdf1(self, x, var: float):
        """One-day CDF given that day's conditional variance (in arch's % units)."""
        z = (x * self.scale - self.mu) / np.sqrt(var)
        return stats.t.cdf(z / self._std_t(), self.nu)

    def ppf1(self, p, var: float):
        z = stats.t.ppf(p, self.nu) * self._std_t()
        return (self.mu + z * np.sqrt(var)) / self.scale

    def simulate_h(self, var0: float, h: int, n: int, rng) -> np.ndarray:
        """Simulate the h-day log return starting from day-1 variance var0."""
        var = np.full(n, var0)
        total = np.zeros(n)
        for _ in range(h):
            e = np.sqrt(var) * rng.standard_t(self.nu, n) * self._std_t()
            total += self.mu + e
            var = self.omega + self.alpha * e**2 + self.beta * var
        return total / self.scale


# Merton jump-diffusion
@dataclass
class MertonModel:
    m: float        # daily diffusion mean
    s: float        # daily diffusion sd
    lam: float      # jumps per day
    mu_j: float
    s_j: float
    K: int = 12     # truncation of the Poisson sum

    def _mixture(self, h: int):
        L = self.lam * h
        k = np.arange(max(self.K, int(L + 8 * np.sqrt(L) + 8)))
        w = stats.poisson.pmf(k, L)
        return w, h * self.m + k * self.mu_j, np.sqrt(h * self.s**2 + k * self.s_j**2)

    def pdf(self, x, h: int = 1):
        w, mu, sd = self._mixture(h)
        return stats.norm.pdf(np.asarray(x)[..., None], mu, sd) @ w

    def cdf(self, x, h: int = 1):
        w, mu, sd = self._mixture(h)
        return stats.norm.cdf(np.asarray(x)[..., None], mu, sd) @ w

    @classmethod
    def fit(cls, r: np.ndarray) -> "MertonModel":
        sd = r.std()
        robust = 1.4826 * np.median(np.abs(r - np.median(r)))  # diffusion part ~ robust sd

        def nll(th):
            mod = cls(th[0], np.exp(th[1]), np.exp(th[2]), th[3], np.exp(th[4]))
            return -np.sum(np.log(mod.pdf(r) + 1e-300))

        x0 = [np.median(r), np.log(robust), np.log(0.05), -0.5 * sd, np.log(2.5 * sd)]
        bounds = [(-0.01, 0.01), (np.log(sd * 0.2), np.log(sd * 1.5)),
                  (np.log(1e-3), np.log(0.5)), (-5 * sd, 5 * sd),
                  (np.log(robust), np.log(20 * sd))]  # jumps at least diffusion-sized
        res = optimize.minimize(nll, x0, method="L-BFGS-B", bounds=bounds)
        th = res.x
        return cls(th[0], np.exp(th[1]), np.exp(th[2]), th[3], np.exp(th[4]))


# Historical bootstrap
def bootstrap_cdf(window_returns: np.ndarray, x: float, h: int = 1) -> float:
    """Empirical CDF of the window's overlapping h-day log returns."""
    agg = np.convolve(window_returns, np.ones(h), "valid") if h > 1 else window_returns
    return float(np.mean(agg <= x))
