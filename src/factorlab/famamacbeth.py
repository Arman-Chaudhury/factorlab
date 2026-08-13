"""Fama-MacBeth regressions and the shared Newey-West (HAC) helper.

Stage 1: at each date t, cross-sectional OLS (with intercept) of forward
h-day returns on the factor z-score matrix — multivariate, so each premium
is conditioned on the other factors. Dates with too few names or a rank-
deficient design are dropped.

Stage 2: the time series of slope estimates is averaged; standard errors
are Newey-West with a Bartlett kernel and lag = h. Overlapping h-day
forward returns mechanically induce MA(h-1) serial correlation in the
slope series, so the naive iid SE would overstate precision by roughly
sqrt(h); the HAC correction restores honest t-statistics.

The NW helper here is the single implementation used by both this module
and the IC analysis in `ic.py`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

# --------------------------------------------------------------------- #
# Newey-West (Bartlett kernel) HAC standard error for a sample mean
# --------------------------------------------------------------------- #


def newey_west_lrv(x: np.ndarray, lag: int) -> float:
    """Bartlett-kernel long-run variance of a demeaned series.

    lrv = gamma_0 + 2 * sum_{l=1..lag} (1 - l/(lag+1)) * gamma_l,
    with autocovariances gamma_l normalized by T (not T-l).
    """
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = x.size
    if n < 2:
        return np.nan
    d = x - x.mean()
    gamma0 = float(d @ d) / n
    lrv = gamma0
    max_lag = min(int(lag), n - 1)
    for l in range(1, max_lag + 1):
        w = 1.0 - l / (max_lag + 1.0)
        gamma_l = float(d[l:] @ d[:-l]) / n
        lrv += 2.0 * w * gamma_l
    # The Bartlett kernel guarantees psd in theory; guard tiny negatives.
    return max(lrv, gamma0 * 1e-12) if gamma0 > 0 else max(lrv, 0.0)


def newey_west_se(x: np.ndarray, lag: int) -> float:
    """HAC standard error of the sample mean of x."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = x.size
    if n < 2:
        return np.nan
    return float(np.sqrt(newey_west_lrv(x, lag) / n))


@dataclass
class NWMeanTest:
    mean: float
    se: float
    tstat: float
    pvalue: float
    n: int


def nw_mean_test(x, lag: int) -> NWMeanTest:
    """Test H0: E[x] = 0 with Newey-West SE; two-sided normal p-value."""
    arr = np.asarray(x, dtype=float)
    arr = arr[~np.isnan(arr)]
    n = arr.size
    if n < 2:
        return NWMeanTest(np.nan, np.nan, np.nan, np.nan, n)
    m = float(arr.mean())
    se = newey_west_se(arr, lag)
    t = m / se if se > 0 else np.nan
    p = 2.0 * stats.norm.sf(abs(t)) if np.isfinite(t) else np.nan
    return NWMeanTest(m, se, t, p, n)


# --------------------------------------------------------------------- #
# Fama-MacBeth
# --------------------------------------------------------------------- #


@dataclass
class FMResult:
    slopes: pd.DataFrame  # dates x (intercept + factors): per-date OLS slopes
    summary: pd.DataFrame  # index = factors (+ intercept): premium/se/t/p/n
    lag: int


def fama_macbeth(
    factors: dict[str, pd.DataFrame],
    fwd_returns: pd.DataFrame,
    lag: int = 21,
    min_names: int = 10,
) -> FMResult:
    """Per-date cross-sectional OLS of forward returns on factor z-scores.

    factors: {name: dates x tickers z-score panel}; all panels and
    fwd_returns must share the ticker axis (they are aligned by label).
    lag: Newey-West lag for the stage-2 mean test; set to the forward-return
    horizon h.
    """
    names = list(factors.keys())
    k = len(names)
    dates = fwd_returns.index
    tickers = fwd_returns.columns
    stacked = np.stack(
        [factors[n].reindex(index=dates, columns=tickers).to_numpy(float) for n in names],
        axis=-1,
    )  # (T, N, k)
    y_all = fwd_returns.to_numpy(float)

    rows = []
    kept_dates = []
    min_obs = max(min_names, k + 2)
    for i in range(len(dates)):
        y = y_all[i]
        X = stacked[i]  # (N, k)
        valid = ~np.isnan(y) & ~np.isnan(X).any(axis=1)
        n = int(valid.sum())
        if n < min_obs:
            continue
        Xv = np.column_stack([np.ones(n), X[valid]])
        yv = y[valid]
        coef, _, rank, _ = np.linalg.lstsq(Xv, yv, rcond=None)
        if rank < k + 1:  # collinear cross-section: drop the date
            continue
        rows.append(coef)
        kept_dates.append(dates[i])

    cols = ["intercept"] + names
    slopes = pd.DataFrame(rows, index=pd.DatetimeIndex(kept_dates), columns=cols)

    summ = {}
    for c in cols:
        r = nw_mean_test(slopes[c].to_numpy(), lag=lag)
        summ[c] = dict(premium=r.mean, se=r.se, tstat=r.tstat, pvalue=r.pvalue, n=r.n)
    summary = pd.DataFrame(summ).T.loc[cols]
    return FMResult(slopes=slopes, summary=summary, lag=lag)
