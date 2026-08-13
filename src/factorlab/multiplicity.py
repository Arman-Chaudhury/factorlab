"""Multiple-testing control: Benjamini-Hochberg FDR and the Deflated Sharpe.

Benjamini-Hochberg controls the expected fraction of false discoveries
across the factor family: with several candidate factors tested at once,
per-test p < 0.05 no longer means what it says.

The Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014) applies the same
honesty to backtests. The Probabilistic Sharpe Ratio

    PSR(SR*) = Phi( (SR - SR*) * sqrt(T - 1)
                    / sqrt(1 - skew*SR + (kurt - 1)/4 * SR^2) )

is the probability that the true Sharpe exceeds a benchmark SR*, accounting
for the sampling error of the SR estimate under non-normal returns (skew,
kurt = non-excess kurtosis; all SRs per-period, not annualized). The DSR
sets SR* to the expected maximum Sharpe among N unskilled trials with
trial-SR variance V, via the Euler-Mascheroni approximation

    E[max SR] ~= sqrt(V) * ((1 - g) * z(1 - 1/N) + g * z(1 - 1/(N e))),

with g ~= 0.5772 and z the standard normal quantile. At N = 1 the benchmark
is 0 and DSR reduces to PSR(0).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

EULER_GAMMA = 0.5772156649015329


# --------------------------------------------------------------------- #
# Benjamini-Hochberg
# --------------------------------------------------------------------- #

def benjamini_hochberg(pvalues, q: float = 0.05):
    """BH step-up FDR control.

    Returns (reject, p_adjusted); if pvalues is a pandas Series both outputs
    are Series with the same index. p_adjusted is the usual monotone
    BH-adjusted p-value (reject <=> p_adjusted <= q). NaN p-values are never
    rejected and get NaN adjusted values.
    """
    is_series = isinstance(pvalues, pd.Series)
    index = pvalues.index if is_series else None
    p = np.asarray(pvalues, dtype=float)
    m_all = p.size
    valid = ~np.isnan(p)
    m = int(valid.sum())

    adj = np.full(m_all, np.nan)
    reject = np.zeros(m_all, dtype=bool)
    if m > 0:
        pv = p[valid]
        order = np.argsort(pv, kind="stable")
        ranked = pv[order] * m / np.arange(1, m + 1)
        ranked = np.minimum.accumulate(ranked[::-1])[::-1]
        ranked = np.minimum(ranked, 1.0)
        adj_valid = np.empty(m)
        adj_valid[order] = ranked
        adj[valid] = adj_valid
        reject[valid] = adj_valid <= q

    if is_series:
        return (
            pd.Series(reject, index=index, name="reject"),
            pd.Series(adj, index=index, name="p_bh"),
        )
    return reject, adj


# --------------------------------------------------------------------- #
# Sharpe machinery
# --------------------------------------------------------------------- #

def sharpe_ratio(returns) -> float:
    """Per-period (non-annualized) Sharpe: mean / std(ddof=1)."""
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    if r.size < 2 or r.std(ddof=1) == 0:
        return np.nan
    return float(r.mean() / r.std(ddof=1))


def probabilistic_sharpe_ratio(
    sr: float, sr_benchmark: float, n_obs: int, skew: float = 0.0, kurt: float = 3.0
) -> float:
    """PSR: P(true SR > sr_benchmark), per Bailey & Lopez de Prado.

    sr and sr_benchmark are per-period; kurt is non-excess (normal = 3).
    """
    if n_obs < 2:
        return np.nan
    denom_sq = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr
    denom_sq = max(denom_sq, 1e-12)
    z = (sr - sr_benchmark) * np.sqrt(n_obs - 1.0) / np.sqrt(denom_sq)
    return float(stats.norm.cdf(z))


def expected_max_sharpe(n_trials: int, var_trial_sr: float) -> float:
    """E[max SR] over n_trials unskilled trials with trial-SR variance V.

    Euler-Mascheroni approximation; 0 for n_trials <= 1 (a single trial has
    no selection effect, so the benchmark stays at zero).
    """
    n = int(n_trials)
    if n <= 1 or var_trial_sr <= 0:
        return 0.0
    g = EULER_GAMMA
    z1 = stats.norm.ppf(1.0 - 1.0 / n)
    z2 = stats.norm.ppf(1.0 - 1.0 / (n * np.e))
    return float(np.sqrt(var_trial_sr) * ((1.0 - g) * z1 + g * z2))


@dataclass
class DSRResult:
    dsr: float  # PSR evaluated at the deflation benchmark sr_star
    psr0: float  # PSR against SR* = 0 (no trial adjustment)
    sr: float  # observed per-period Sharpe
    sr_star: float  # expected max SR under n_trials
    n_trials: int
    n_obs: int
    var_trial_sr: float
    skew: float
    kurt: float


def deflated_sharpe_ratio(
    returns, n_trials: int, var_trial_sr: float | None = None
) -> DSRResult:
    """DSR of a return series given the number of configurations tried.

    var_trial_sr is the variance of Sharpe ratios across trials. If not
    supplied it defaults to the sampling variance of the SR estimator,
    (1 + SR^2/2)/T — the dispersion N unskilled trials would exhibit from
    noise alone, which is the natural null for "how lucky could the best
    of N look".
    """
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    n_obs = r.size
    sr = sharpe_ratio(r)
    skew = float(stats.skew(r)) if n_obs > 2 else 0.0
    kurt = float(stats.kurtosis(r, fisher=False)) if n_obs > 3 else 3.0
    if var_trial_sr is None:
        var_trial_sr = (1.0 + 0.5 * sr * sr) / max(n_obs, 2)
    sr_star = expected_max_sharpe(n_trials, var_trial_sr)
    dsr = probabilistic_sharpe_ratio(sr, sr_star, n_obs, skew, kurt)
    psr0 = probabilistic_sharpe_ratio(sr, 0.0, n_obs, skew, kurt)
    return DSRResult(
        dsr=dsr,
        psr0=psr0,
        sr=sr,
        sr_star=sr_star,
        n_trials=int(n_trials),
        n_obs=n_obs,
        var_trial_sr=float(var_trial_sr),
        skew=skew,
        kurt=kurt,
    )
