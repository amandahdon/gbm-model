import numpy as np

from gbm.backtest import christoffersen_pvalue, kupiec_pvalue, run_backtest, score
from gbm.models import MertonModel


def test_kupiec_accepts_correct_rate_and_rejects_wrong_one():
    rng = np.random.default_rng(0)
    assert kupiec_pvalue(rng.random(5000) < 0.01, 0.01) > 0.01
    assert kupiec_pvalue(rng.random(5000) < 0.03, 0.01) < 1e-6
    assert kupiec_pvalue(np.zeros(100, bool), 0.01) > 0.05  # zero breaches in 100 is plausible


def test_christoffersen_detects_clustering():
    rng = np.random.default_rng(1)
    iid = rng.random(5000) < 0.02
    clustered = np.zeros(5000, bool)
    for s in rng.choice(4990, 20, replace=False):
        clustered[s:s + 5] = True
    assert christoffersen_pvalue(iid) > 0.01
    assert christoffersen_pvalue(clustered) < 1e-6


def test_gbm_is_calibrated_on_gbm_data():
    rng = np.random.default_rng(2)
    r = rng.normal(0.0003, 0.012, 2_000)
    pit = run_backtest(r, window=500, refit=250, seed=0)
    s = score(pit[1])
    assert s.loc["GBM", "KS distance"] < 0.05
    assert 0.003 < s.loc["GBM", "breach 99% VaR"] < 0.02


def test_merton_fit_finds_jumps():
    rng = np.random.default_rng(3)
    n = 5_000
    jumps = rng.poisson(0.02, n)
    r = rng.normal(0, 0.008, n) + jumps * -0.04 + np.sqrt(jumps) * 0.02 * rng.standard_normal(n)
    m = MertonModel.fit(r)
    assert 0.01 < m.lam < 0.04
    assert m.mu_j < -0.02
    assert abs(m.s - 0.008) < 0.002
