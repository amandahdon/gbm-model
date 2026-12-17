r"""Monte Carlo pricing and risk under GBM, with closed-form benchmarks.

Every Monte Carlo estimator returns (estimate, standard_error), so its accuracy
can be checked against the closed form.

Variance reduction
------------------
- antithetic: pair each Z with -Z. This helps when the payoff is monotone in Z.
- control variate: subtract beta * (C - E[C]) for some C whose mean E[C] is known.
  For European options C = discounted S_T (E[C] = S_0 under the risk-neutral
  measure). For arithmetic Asian options C = the *geometric* Asian payoff, which
  has a closed form (Kemna & Vorst, 1990).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from .simulate import _rng, brownian_paths, gbm_exact, gbm_terminal


# Closed forms
def bs_price(S0, K, T, r, sigma, kind: str = "call") -> float:
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if kind == "call":
        return S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S0 * norm.cdf(-d1)


def geometric_asian_call(S0, K, T, r, sigma, m: int) -> float:
    """Closed form for a discretely monitored geometric-average Asian call (m dates, t_i = iT/m)."""
    dt = T / m
    mean = np.log(S0) + (r - 0.5 * sigma**2) * dt * (m + 1) / 2
    var = sigma**2 * dt * (m + 1) * (2 * m + 1) / (6 * m)
    sd = np.sqrt(var)
    d1 = (mean - np.log(K) + var) / sd
    return np.exp(-r * T) * (np.exp(mean + 0.5 * var) * norm.cdf(d1) - K * norm.cdf(d1 - sd))


def hit_prob_down(S0, B, T, mu, sigma) -> float:
    """P(min_{t<=T} S_t <= B) for B < S0, continuous monitoring (reflection principle)."""
    nu, b = mu - 0.5 * sigma**2, np.log(B / S0)
    sT = sigma * np.sqrt(T)
    return float(norm.cdf((b - nu * T) / sT) + np.exp(2 * nu * b / sigma**2) * norm.cdf((b + nu * T) / sT))


def gbm_var_es(mu, sigma, h: float, alpha: float = 0.99) -> tuple[float, float]:
    """VaR and ES of the *simple* return loss -(S_h/S_0 - 1) under GBM. Positive = loss."""
    m, s = (mu - 0.5 * sigma**2) * h, sigma * np.sqrt(h)
    q = m + s * norm.ppf(1 - alpha)  # lower log-return quantile
    var = 1 - np.exp(q)
    # E[e^X | X <= q] for X ~ N(m, s^2)
    tail_mean = np.exp(m + 0.5 * s**2) * norm.cdf((q - m - s**2) / s) / (1 - alpha)
    return float(var), float(1 - tail_mean)


def empirical_var_es(simple_returns: np.ndarray, alpha: float = 0.99) -> tuple[float, float]:
    losses = -np.asarray(simple_returns)
    var = np.quantile(losses, alpha)
    return float(var), float(losses[losses >= var].mean())


# Monte Carlo estimators
def _mean_se(x: np.ndarray) -> tuple[float, float]:
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(x.size))


def _control(y: np.ndarray, c: np.ndarray, c_mean: float) -> np.ndarray:
    """Optimal control-variate adjustment: beta = Cov(Y, C) / Var(C)."""
    beta = np.cov(y, c)[0, 1] / c.var(ddof=1)
    return y - beta * (c - c_mean)


def mc_european(S0, K, T, r, sigma, n: int, method: str = "plain", kind: str = "call", rng=None):
    rng = _rng(rng)
    disc = np.exp(-r * T)
    payoff = (lambda s: np.maximum(s - K, 0)) if kind == "call" else (lambda s: np.maximum(K - s, 0))
    if method == "antithetic":
        ST = gbm_terminal(S0, r, sigma, T, 2 * (n // 2), rng, antithetic=True)
        h = n // 2
        pair_avg = 0.5 * (payoff(ST[:h]) + payoff(ST[h:])) * disc  # pairs are the i.i.d. units
        return _mean_se(pair_avg)
    ST = gbm_terminal(S0, r, sigma, T, n, rng)
    y = disc * payoff(ST)
    if method == "control":
        y = _control(y, disc * ST, S0)
    return _mean_se(y)


def mc_asian_call(S0, K, T, r, sigma, m: int, n: int, method: str = "plain", rng=None):
    """Arithmetic-average Asian call, averaging S at t_i = iT/m, i = 1..m."""
    rng = _rng(rng)
    disc = np.exp(-r * T)
    anti = method == "antithetic"
    _, W = brownian_paths(2 * (n // 2) if anti else n, m, T, rng, antithetic=anti)
    S = gbm_exact(S0, r, sigma, T, W)[:, 1:]
    y = disc * np.maximum(S.mean(axis=1) - K, 0)
    if anti:
        h = y.size // 2
        return _mean_se(0.5 * (y[:h] + y[h:]))
    if method == "control":
        g = disc * np.maximum(np.exp(np.log(S).mean(axis=1)) - K, 0)
        y = _control(y, g, geometric_asian_call(S0, K, T, r, sigma, m))
    return _mean_se(y)


def mc_hit_prob_down(S0, B, T, mu, sigma, m: int, n: int, bridge: bool = False, rng=None):
    """MC estimate of P(min S <= B) with m monitoring dates.

    Checking only at grid points misses crossings *between* them, so the plain
    estimate is biased low. With ``bridge=True`` each step adds the exact
    Brownian-bridge probability of crossing between two grid points that are
    both above the barrier: exp(-2 (x_k - b)(x_{k+1} - b) / (sigma^2 dt)), in log space.
    """
    rng = _rng(rng)
    _, W = brownian_paths(n, m, T, rng)
    X = np.log(gbm_exact(S0, mu, sigma, T, W) / S0)
    b = np.log(B / S0)
    hit_grid = (X <= b).any(axis=1)
    if not bridge:
        return _mean_se(hit_grid.astype(float))
    dt = T / m
    a, c = X[:, :-1] - b, X[:, 1:] - b
    p_cross = np.where((a > 0) & (c > 0), np.exp(-2 * a * c / (sigma**2 * dt)), 1.0)
    p_hit = np.where(hit_grid, 1.0, 1 - np.prod(1 - p_cross, axis=1))
    return _mean_se(p_hit)
