import numpy as np

from gbm.calibrate import fit_gbm
from gbm.simulate import brownian_paths, gbm_exact


def test_mle_recovers_parameters_from_simulated_gbm():
    mu, sigma, years = 0.10, 0.25, 400  # long sample so mu is identifiable
    n = 252 * years
    _, W = brownian_paths(1, n, T=years, rng=3)
    S = gbm_exact(100.0, mu, sigma, years, W)[0]
    fit = fit_gbm(np.diff(np.log(S)))
    assert abs(fit.sigma - sigma) < 4 * fit.se_sigma
    assert abs(fit.mu - mu) < 4 * fit.se_mu
    np.testing.assert_allclose(fit.se_mu, sigma / np.sqrt(years), rtol=0.05)
