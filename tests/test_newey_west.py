"""Test area 3: Newey-West HAC standard errors."""

import numpy as np

from factorlab.famamacbeth import newey_west_lrv, newey_west_se, nw_mean_test


def reference_nw_se(x: np.ndarray, lag: int) -> float:
    """Independent straightforward-loop reference implementation."""
    x = np.asarray(x, float)
    n = len(x)
    d = x - x.mean()
    lrv = np.mean(d * d)
    for l in range(1, lag + 1):
        gamma = 0.0
        for t in range(l, n):
            gamma += d[t] * d[t - l]
        gamma /= n
        lrv += 2.0 * (1.0 - l / (lag + 1.0)) * gamma
    return np.sqrt(lrv / n)


def _ar1(n, rho, sigma=1.0, seed=3):
    rng = np.random.default_rng(seed)
    eps = rng.standard_normal(n) * sigma
    x = np.empty(n)
    x[0] = eps[0] / np.sqrt(1 - rho**2)
    for t in range(1, n):
        x[t] = rho * x[t - 1] + eps[t]
    return x


def test_matches_reference_implementation():
    x = _ar1(500, rho=0.5)
    for lag in (0, 1, 5, 21):
        assert np.isclose(newey_west_se(x, lag), reference_nw_se(x, lag), rtol=1e-12)


def test_nw_exceeds_naive_under_positive_autocorrelation():
    x = _ar1(2000, rho=0.6)
    naive = x.std(ddof=0) / np.sqrt(len(x))
    assert newey_west_se(x, lag=21) > 1.3 * naive


def test_white_noise_close_to_naive():
    rng = np.random.default_rng(11)
    x = rng.standard_normal(20000)
    naive = x.std(ddof=0) / np.sqrt(len(x))
    assert np.isclose(newey_west_se(x, lag=10), naive, rtol=0.05)


def test_ar1_matches_analytic_long_run_variance():
    """For AR(1), LRV = sigma_eps^2 / (1-rho)^2; NW with a generous lag
    should approach it on a long sample."""
    rho, sigma, n = 0.5, 1.0, 400_000
    x = _ar1(n, rho=rho, sigma=sigma, seed=9)
    analytic_lrv = sigma**2 / (1.0 - rho) ** 2
    est_lrv = newey_west_lrv(x, lag=200)
    assert np.isclose(est_lrv, analytic_lrv, rtol=0.05)


def test_nw_mean_test_zero_mean_not_significant():
    x = _ar1(5000, rho=0.4, seed=21)
    r = nw_mean_test(x, lag=21)
    assert abs(r.tstat) < 3.0
    assert 0.0 <= r.pvalue <= 1.0
    # a large shift is detected
    r2 = nw_mean_test(x + 1.0, lag=21)
    assert r2.tstat > 10.0
