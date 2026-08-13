"""Information-coefficient analysis.

The IC at date t is the Spearman rank correlation between the factor
cross-section at t and the forward h-day return cross-section aligned at t.
Because forward windows overlap day to day, consecutive ICs share h-1 days
of return data and the IC series is serially correlated by construction
(~MA(h-1)); the t-statistic on the mean IC therefore uses the shared
Newey-West helper with lag = h.

Reported: mean IC, IC std, annualized IC information ratio
(mean/std * sqrt(252/h) — ICs are one-per-day even though the horizon is h),
NW t-stat and p-value, and an IC decay curve across horizons.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import PanelData
from .famamacbeth import nw_mean_test

DEFAULT_DECAY_HORIZONS = (1, 5, 10, 21, 42, 63)


def _rowwise_spearman(
    a: pd.DataFrame, b: pd.DataFrame, min_names: int = 10
) -> pd.Series:
    """Per-row Spearman correlation of two aligned wide frames (vectorized).

    Equivalent to scipy.stats.spearmanr row by row (average ranks for ties,
    pairwise-complete observations), but computed with pandas ranking and
    row-wise Pearson algebra for speed.
    """
    b = b.reindex(index=a.index, columns=a.columns)
    mask = a.notna() & b.notna()
    am = a.where(mask)
    bm = b.where(mask)
    ra = am.rank(axis=1).to_numpy(float)
    rb = bm.rank(axis=1).to_numpy(float)
    n = mask.sum(axis=1).to_numpy(float)

    with np.errstate(invalid="ignore", divide="ignore"):
        ma = np.nansum(ra, axis=1) / n
        mb = np.nansum(rb, axis=1) / n
        da = ra - ma[:, None]
        db = rb - mb[:, None]
        num = np.nansum(da * db, axis=1)
        den = np.sqrt(np.nansum(da * da, axis=1) * np.nansum(db * db, axis=1))
        ic = num / den
    ic[(n < min_names) | ~np.isfinite(ic)] = np.nan
    return pd.Series(ic, index=a.index, name="ic")


def ic_series(
    factor: pd.DataFrame,
    fwd_returns: pd.DataFrame,
    min_names: int = 10,
) -> pd.Series:
    """Daily Spearman IC series between factor at t and forward return at t."""
    return _rowwise_spearman(factor, fwd_returns, min_names=min_names).dropna()


def ic_summary(ic: pd.Series, h: int = 21) -> dict:
    """Mean IC, std, annualized IR, and NW t-stat (lag = h) on the IC series."""
    arr = ic.dropna().to_numpy(float)
    r = nw_mean_test(arr, lag=h)
    std = float(arr.std(ddof=1)) if arr.size > 1 else np.nan
    ir_ann = r.mean / std * np.sqrt(252.0 / h) if std and std > 0 else np.nan
    return dict(
        mean_ic=r.mean,
        std_ic=std,
        ic_ir_ann=float(ir_ann),
        nw_tstat=r.tstat,
        pvalue=r.pvalue,
        n_dates=r.n,
    )


def ic_table(
    factors: dict[str, pd.DataFrame],
    fwd_returns: pd.DataFrame,
    h: int = 21,
    min_names: int = 10,
) -> pd.DataFrame:
    """One summary row per factor (index = factor name)."""
    rows = {
        name: ic_summary(ic_series(f, fwd_returns, min_names=min_names), h=h)
        for name, f in factors.items()
    }
    return pd.DataFrame(rows).T


def ic_decay(
    factor: pd.DataFrame,
    panel: PanelData,
    horizons: tuple[int, ...] = DEFAULT_DECAY_HORIZONS,
    min_names: int = 10,
) -> pd.Series:
    """Mean IC of the factor against forward returns at several horizons."""
    out = {}
    for h in horizons:
        s = ic_series(factor, panel.forward_returns(h), min_names=min_names)
        out[h] = float(s.mean()) if len(s) else np.nan
    return pd.Series(out, name="mean_ic")


def ic_decay_table(
    factors: dict[str, pd.DataFrame],
    panel: PanelData,
    horizons: tuple[int, ...] = DEFAULT_DECAY_HORIZONS,
    min_names: int = 10,
) -> pd.DataFrame:
    """Rows = horizons, columns = factors, values = mean IC."""
    return pd.DataFrame(
        {
            name: ic_decay(f, panel, horizons=horizons, min_names=min_names)
            for name, f in factors.items()
        }
    )
