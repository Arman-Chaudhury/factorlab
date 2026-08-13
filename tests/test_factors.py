"""Test area 6: winsorize/z-score invariants; factor scoring safety."""

import numpy as np
import pandas as pd

from factorlab.factors import (
    compute_factors,
    cross_sectional_score,
    winsorize,
    zscore,
)


def _random_df(seed=13, n_dates=50, n_names=40):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n_dates)
    cols = [f"T{i:02d}" for i in range(n_names)]
    return pd.DataFrame(rng.standard_normal((n_dates, n_names)) * 3.0, idx, cols)


def test_zscore_per_date_mean_zero_std_one(factors):
    for name, z in factors.items():
        valid = z.dropna(how="all")
        assert len(valid) > 0, name
        means = valid.mean(axis=1)
        stds = valid.std(axis=1, ddof=0)
        assert np.allclose(means, 0.0, atol=1e-10), name
        assert np.allclose(stds, 1.0, atol=1e-10), name


def test_winsorize_respects_bounds():
    df = _random_df()
    w = winsorize(df, 0.01, 0.99)
    lo = df.quantile(0.01, axis=1)
    hi = df.quantile(0.99, axis=1)
    assert (w.ge(lo, axis=0) & w.le(hi, axis=0)).all().all()
    # interior values untouched
    interior = df.gt(lo, axis=0) & df.lt(hi, axis=0)
    pd.testing.assert_frame_equal(df[interior], w[interior])


def test_winsorize_caps_outliers():
    df = _random_df(seed=1, n_names=200)
    df.iloc[5, 0] = 1e9
    w = winsorize(df)
    assert w.iloc[5, 0] < 1e9
    assert w.iloc[5, 0] <= df.iloc[5].quantile(0.99) + 1e-12


def test_nan_safety_and_min_names():
    df = _random_df(seed=2)
    df.iloc[3, :35] = np.nan  # only 5 valid names on that date
    df.iloc[7, 0] = np.nan  # a stray NaN elsewhere
    z = cross_sectional_score(df, min_names=10)
    assert z.iloc[3].isna().all()  # thin row wiped
    assert np.isnan(z.iloc[7, 0])  # NaN stays NaN
    row7 = z.iloc[7].dropna()
    assert len(row7) == df.shape[1] - 1
    assert np.isclose(row7.mean(), 0.0, atol=1e-10)
    assert np.isclose(row7.std(ddof=0), 1.0, atol=1e-10)


def test_zscore_constant_row_is_nan():
    df = _random_df(seed=4)
    df.iloc[9] = 1.0
    z = zscore(df, min_names=10)
    assert z.iloc[9].isna().all()


def test_compute_factors_shapes_and_warmup(panel):
    out = compute_factors(panel)
    assert set(out) == {"momentum", "reversal", "low_vol", "illiquidity"}
    for name, z in out.items():
        assert z.shape == panel.close.shape, name
        assert z.index.equals(panel.dates)
    # momentum needs 252 days of history: early rows are NaN
    assert out["momentum"].iloc[:251].isna().all().all()
    assert out["momentum"].iloc[300].notna().all()
    # reversal needs only 21 days
    assert out["reversal"].iloc[25].notna().all()
