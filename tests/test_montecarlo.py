import numpy as np
import pytest

from gbm.montecarlo import (bs_price, geometric_asian_call, gbm_var_es, hit_prob_down,
                            mc_asian_call, mc_european, mc_hit_prob_down)
from gbm.simulate import gbm_terminal

P = dict(S0=100.0, K=105.0, T=1.0, r=0.04, sigma=0.25)


def test_put_call_parity():
    c, p = bs_price(**P), bs_price(**P, kind="put")
    assert np.isclose(c - p, P["S0"] - P["K"] * np.exp(-P["r"] * P["T"]))


@pytest.mark.parametrize("method", ["plain", "antithetic", "control"])
@pytest.mark.parametrize("kind", ["call", "put"])
def test_mc_european_within_3se_of_black_scholes(method, kind):
    est, se = mc_european(**P, n=200_000, method=method, kind=kind, rng=7)
    assert abs(est - bs_price(**P, kind=kind)) < 3 * se


def test_variance_reduction_actually_reduces_se():
    _, se_plain = mc_european(**P, n=100_000, rng=1)
    _, se_anti = mc_european(**P, n=100_000, method="antithetic", rng=1)
    _, se_cv = mc_european(**P, n=100_000, method="control", rng=1)
    assert se_anti < se_plain and se_cv < se_plain / 2


def test_geometric_asian_closed_form_matches_mc():
    rng = np.random.default_rng(0)
    from gbm.simulate import brownian_paths, gbm_exact
    m = 12
    _, W = brownian_paths(400_000, m, P["T"], rng)
    S = gbm_exact(P["S0"], P["r"], P["sigma"], P["T"], W)[:, 1:]
    pay = np.exp(-P["r"]) * np.maximum(np.exp(np.log(S).mean(1)) - P["K"], 0)
    assert abs(pay.mean() - geometric_asian_call(**P, m=m)) < 3 * pay.std() / np.sqrt(pay.size)


def test_asian_control_variate_is_consistent_and_tight():
    est_p, se_p = mc_asian_call(**P, m=12, n=100_000, rng=2)
    est_c, se_c = mc_asian_call(**P, m=12, n=100_000, method="control", rng=3)
    assert abs(est_p - est_c) < 3 * se_p
    assert se_c < se_p / 10


def test_bridge_removes_discrete_monitoring_bias():
    args = dict(S0=100.0, B=80.0, T=1.0, mu=0.05, sigma=0.3)
    exact = hit_prob_down(**args)
    plain, _ = mc_hit_prob_down(**args, m=12, n=100_000, rng=4)
    bridged, se = mc_hit_prob_down(**args, m=12, n=100_000, bridge=True, rng=4)
    assert plain < exact - 0.02  # biased low
    assert abs(bridged - exact) < 3 * se


def test_gbm_var_es_closed_form_matches_simulation():
    mu, sigma, h = 0.08, 0.2, 10 / 252
    var, es = gbm_var_es(mu, sigma, h, 0.99)
    R = gbm_terminal(1.0, mu, sigma, h, 2_000_000, rng=5) - 1
    losses = -R
    assert np.isclose(np.quantile(losses, 0.99), var, rtol=0.02)
    assert np.isclose(losses[losses >= var].mean(), es, rtol=0.02)
    assert es > var > 0
