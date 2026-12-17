import numpy as np

from gbm.simulate import brownian_paths, gbm_euler, gbm_exact, gbm_milstein, gbm_terminal


def test_brownian_increments_have_variance_dt():
    _, W = brownian_paths(50_000, 10, T=2.0, rng=0)
    assert abs(W[:, -1].var() - 2.0) < 0.05
    assert np.all(W[:, 0] == 0)


def test_antithetic_paths_mirror():
    _, W = brownian_paths(10, 5, T=1.0, rng=0, antithetic=True)
    np.testing.assert_allclose(W[:5], -W[5:])


def test_gbm_terminal_moments_match_lognormal():
    S0, mu, sigma, T = 100.0, 0.07, 0.3, 2.0
    S = gbm_terminal(S0, mu, sigma, T, 400_000, rng=1)
    se = S.std() / np.sqrt(S.size)
    assert abs(S.mean() - S0 * np.exp(mu * T)) < 4 * se
    assert abs(np.median(S) - S0 * np.exp((mu - sigma**2 / 2) * T)) < 0.5


def test_schemes_converge_to_exact_on_fine_grid():
    _, W = brownian_paths(2_000, 4_096, T=1.0, rng=2)
    ex = gbm_exact(100, 0.1, 0.3, 1.0, W)[:, -1]
    eu = gbm_euler(100, 0.1, 0.3, 1.0, W)[:, -1]
    mi = gbm_milstein(100, 0.1, 0.3, 1.0, W)[:, -1]
    assert np.mean(np.abs(eu - ex)) < 0.2
    assert np.mean(np.abs(mi - ex)) < np.mean(np.abs(eu - ex)) / 5
