"""Vectorized Spearman IC vs scipy reference; IC decay sanity."""

import numpy as np
import pandas as pd
from scipy import stats

from factorlab.ic import _rowwise_spearman, ic_decay, ic_series

from conftest import H


def test_rowwise_spearman_matches_scipy():
    rng = np.random.default_rng(17)
    idx = pd.bdate_range("2021-01-01", periods=30)
    cols = [f"T{i}" for i in range(50)]
    a = pd.DataFrame(rng.standard_normal((30, 50)), idx, cols)
    b = pd.DataFrame(rng.standard_normal((30, 50)) + 0.3 * a.to_numpy(), idx, cols)
    a.iloc[2, :5] = np.nan
    b.iloc[2, 5:9] = np.nan
    a.iloc[10, :45] = np.nan  # only 5 overlapping -> below min_names

    got = _rowwise_spearman(a, b, min_names=10)
    for i in range(30):
        mask = a.iloc[i].notna() & b.iloc[i].notna()
        if mask.sum() < 10:
            assert np.isnan(got.iloc[i])
            continue
        ref = stats.spearmanr(a.iloc[i][mask], b.iloc[i][mask]).statistic
        assert np.isclose(got.iloc[i], ref, atol=1e-12), i


def test_ic_series_drops_nan_dates(factors, fwd):
    ic = ic_series(factors["momentum"], fwd)
    assert ic.notna().all()
    # warmup (first 252 days) and the last h days can't have an IC
    assert ic.index[0] >= fwd.index[251]
    assert ic.index[-1] <= fwd.index[-H - 1]
    assert ic.abs().max() <= 1.0


def test_ic_decay_shape_and_signal(market, factors, panel):
    decay = ic_decay(factors["momentum"], panel, horizons=(1, 5, 21))
    assert list(decay.index) == [1, 5, 21]
    # planted persistent drift: momentum IC positive at every horizon
    assert (decay > 0).all()
