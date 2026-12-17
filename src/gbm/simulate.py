r"""Brownian motion and GBM path simulation.

GBM SDE:   dS = mu S dt + sigma S dW
Solution:  S_t = S_0 exp((mu - sigma^2/2) t + sigma W_t)     (Ito's lemma on log S)

Every simulator can take a pre-drawn Brownian path ``W``. That lets the exact,
Euler and Milstein schemes be compared on the *same* randomness, which is what
measuring strong convergence requires.
"""

from __future__ import annotations

import numpy as np


def _rng(rng: np.random.Generator | int | None) -> np.random.Generator:
    return rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)


def brownian_paths(
    n_paths: int, n_steps: int, T: float, rng=None, antithetic: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Standard Brownian motion on [0, T]. Returns (t, W), W has shape (n_paths, n_steps+1).

    With ``antithetic=True`` the second half of the paths is the mirror image (-W)
    of the first half. That variance-reduction trick is used in montecarlo.py.
    """
    rng = _rng(rng)
    dt = T / n_steps
    n_draw = (n_paths + 1) // 2 if antithetic else n_paths
    dW = rng.standard_normal((n_draw, n_steps)) * np.sqrt(dt)
    if antithetic:
        dW = np.concatenate([dW, -dW])[:n_paths]
    W = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(dW, axis=1)], axis=1)
    return np.linspace(0.0, T, n_steps + 1), W


def coarsen(W: np.ndarray, factor: int) -> np.ndarray:
    """Sub-sample a fine Brownian path, giving the same path on a coarser grid."""
    return W[:, ::factor]


def gbm_exact(S0, mu, sigma, T, W: np.ndarray) -> np.ndarray:
    """Exact GBM on the grid of ``W``: no discretisation error at all."""
    t = np.linspace(0.0, T, W.shape[1])
    return S0 * np.exp((mu - 0.5 * sigma**2) * t + sigma * W)


def gbm_euler(S0, mu, sigma, T, W: np.ndarray) -> np.ndarray:
    """Euler–Maruyama: S_{k+1} = S_k (1 + mu dt + sigma dW). Strong order 0.5, weak order 1."""
    dt = T / (W.shape[1] - 1)
    dW = np.diff(W, axis=1)
    factors = 1.0 + mu * dt + sigma * dW
    return S0 * np.concatenate([np.ones((W.shape[0], 1)), np.cumprod(factors, axis=1)], axis=1)


def gbm_milstein(S0, mu, sigma, T, W: np.ndarray) -> np.ndarray:
    """Milstein adds the 0.5 sigma^2 (dW^2 - dt) correction term. Strong order 1."""
    dt = T / (W.shape[1] - 1)
    dW = np.diff(W, axis=1)
    factors = 1.0 + mu * dt + sigma * dW + 0.5 * sigma**2 * (dW**2 - dt)
    return S0 * np.concatenate([np.ones((W.shape[0], 1)), np.cumprod(factors, axis=1)], axis=1)


def gbm_terminal(S0, mu, sigma, T, n_paths: int, rng=None, antithetic: bool = False) -> np.ndarray:
    """Only S_T, sampled in one exact step (all most pricing problems need)."""
    rng = _rng(rng)
    n_draw = (n_paths + 1) // 2 if antithetic else n_paths
    Z = rng.standard_normal(n_draw)
    if antithetic:
        Z = np.concatenate([Z, -Z])[:n_paths]
    return S0 * np.exp((mu - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)
