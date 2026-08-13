"""Test area 4: Deflated Sharpe Ratio and Benjamini-Hochberg."""

import numpy as np
import pandas as pd

from factorlab.multiplicity import (
    benjamini_hochberg,
    deflated_sharpe_ratio,
    expected_max_sharpe,
    probabilistic_sharpe_ratio,
    sharpe_ratio,
)


def _returns(seed=5, n=1260, mean=8e-4, vol=1e-2):
    rng = np.random.default_rng(seed)
    return rng.standard_normal(n) * vol + mean


def test_dsr_reduces_to_psr_at_one_trial():
    r = _returns()
    d = deflated_sharpe_ratio(r, n_trials=1)
    assert d.sr_star == 0.0
    assert np.isclose(d.dsr, d.psr0, atol=1e-15)
    assert np.isclose(
        d.dsr, probabilistic_sharpe_ratio(d.sr, 0.0, len(r), d.skew, d.kurt)
    )


def test_dsr_monotonically_decreasing_in_trials():
    r = _returns()
    trials = [1, 2, 3, 5, 10, 25, 50, 100, 500]
    dsrs = [deflated_sharpe_ratio(r, n_trials=n).dsr for n in trials]
    for a, b in zip(dsrs, dsrs[1:]):
        assert b < a
    assert dsrs[0] > 0.9  # genuine positive drift: high PSR at one trial


def test_expected_max_sharpe_properties():
    assert expected_max_sharpe(1, 0.01) == 0.0
    assert expected_max_sharpe(0, 0.01) == 0.0
    vals = [expected_max_sharpe(n, 0.01) for n in (2, 5, 10, 100, 1000)]
    assert all(b > a for a, b in zip(vals, vals[1:]))
    assert all(v > 0 for v in vals)
    # scales with sqrt of trial variance
    assert np.isclose(
        expected_max_sharpe(10, 0.04), 2.0 * expected_max_sharpe(10, 0.01)
    )


def test_psr_increases_with_sharpe():
    a = probabilistic_sharpe_ratio(0.05, 0.0, 1000)
    b = probabilistic_sharpe_ratio(0.10, 0.0, 1000)
    assert b > a
    assert 0.0 <= a <= 1.0 and 0.0 <= b <= 1.0


def test_sharpe_ratio_basic():
    r = np.array([0.01, -0.01, 0.02, 0.0])
    assert np.isclose(sharpe_ratio(r), r.mean() / r.std(ddof=1))


def test_benjamini_hochberg_manual_case():
    p = pd.Series([0.01, 0.02, 0.03, 0.9], index=list("abcd"))
    reject, adj = benjamini_hochberg(p, q=0.05)
    assert list(reject) == [True, True, True, False]
    assert np.allclose(adj.to_numpy(), [0.04, 0.04, 0.04, 0.9])


def test_benjamini_hochberg_edge_cases():
    # all null-ish: nothing rejected
    reject, adj = benjamini_hochberg(np.array([0.2, 0.5, 0.8]), q=0.05)
    assert not reject.any()
    # NaN-safe
    reject, adj = benjamini_hochberg(np.array([0.001, np.nan, 0.9]), q=0.05)
    assert reject[0] and not reject[2] and not reject[1]
    assert np.isnan(adj[1])
