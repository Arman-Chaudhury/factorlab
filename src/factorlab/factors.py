"""Factor definitions and cross-sectional scoring.

All raw factors are functions of data up to and including the observation
date t (rolling windows over past prices/volumes only — no lookahead).
Scoring is per-date: winsorize at the 1st/99th cross-sectional percentiles,
then z-score (mean 0, population std 1) across names. Dates with fewer than
`min_names` valid observations are set to NaN wholesale so downstream
statistics never run on a thin cross-section.

Sign conventions: every factor is oriented so that a HIGHER value means a
HIGHER expected return under the standard premium:

  * momentum_12_1        — 252d return skipping the most recent 21d
  * short_term_reversal  — NEGATIVE 21d return (reversal: recent losers win)
  * low_volatility       — NEGATIVE 252d realized vol (low-vol anomaly)
  * amihud_illiquidity   — mean |ret| / dollar volume over 63d (illiquidity
                           premium: harder-to-trade names earn more, so the
                           raw Amihud measure is already premium-positive)
"""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd

from .data import PanelData

DEFAULT_MIN_NAMES = 10


# --------------------------------------------------------------------- #
# Raw factors
# --------------------------------------------------------------------- #

def momentum_12_1(panel: PanelData) -> pd.DataFrame:
    """12-1 price momentum: return over t-252..t-21 (skip the last month)."""
    c = panel.close
    return c.shift(21) / c.shift(252) - 1.0


def short_term_reversal(panel: PanelData) -> pd.DataFrame:
    """Negative of the trailing 21d return."""
    c = panel.close
    return -(c / c.shift(21) - 1.0)


def low_volatility(panel: PanelData) -> pd.DataFrame:
    """Negative of the 252d realized daily-return volatility."""
    return -panel.returns().rolling(252).std()


def amihud_illiquidity(panel: PanelData) -> pd.DataFrame:
    """Mean |ret| / dollar volume over 63d (higher = more illiquid).

    Oriented so a higher score implies a higher expected return, i.e. a
    positive illiquidity premium loads positively on this factor.
    """
    ratio = panel.returns().abs() / panel.dollar_volume()
    return ratio.rolling(63).mean()


RAW_FACTORS: dict[str, Callable[[PanelData], pd.DataFrame]] = {
    "momentum": momentum_12_1,
    "reversal": short_term_reversal,
    "low_vol": low_volatility,
    "illiquidity": amihud_illiquidity,
}


# --------------------------------------------------------------------- #
# Cross-sectional scoring
# --------------------------------------------------------------------- #

def winsorize(
    df: pd.DataFrame, lower: float = 0.01, upper: float = 0.99
) -> pd.DataFrame:
    """Clip each date's cross-section at its lower/upper quantiles (NaN-safe)."""
    lo = df.quantile(lower, axis=1)
    hi = df.quantile(upper, axis=1)
    return df.clip(lower=lo, upper=hi, axis=0)


def zscore(df: pd.DataFrame, min_names: int = DEFAULT_MIN_NAMES) -> pd.DataFrame:
    """Per-date z-score: (x - mean) / population std across names.

    Rows with fewer than min_names valid values, or zero cross-sectional
    dispersion, become all-NaN.
    """
    mean = df.mean(axis=1)
    std = df.std(axis=1, ddof=0)
    z = df.sub(mean, axis=0).div(std, axis=0)
    bad = (df.notna().sum(axis=1) < min_names) | (std <= 0) | std.isna()
    z.loc[bad] = float("nan")
    return z


def cross_sectional_score(
    df: pd.DataFrame,
    lower: float = 0.01,
    upper: float = 0.99,
    min_names: int = DEFAULT_MIN_NAMES,
) -> pd.DataFrame:
    """Winsorize then z-score, per date."""
    return zscore(winsorize(df, lower, upper), min_names=min_names)


def compute_factors(
    panel: PanelData,
    min_names: int = DEFAULT_MIN_NAMES,
    extra_raw: dict[str, pd.DataFrame] | None = None,
) -> dict[str, pd.DataFrame]:
    """Compute all standard factors (plus any extra raw panels), scored.

    Returns {name: z-scored DataFrame}, aligned to the panel's dates.
    `extra_raw` panels (e.g. placebo factors or a planted true factor) go
    through the identical winsorize/z-score pipeline.
    """
    out: dict[str, pd.DataFrame] = {}
    for name, fn in RAW_FACTORS.items():
        out[name] = cross_sectional_score(fn(panel), min_names=min_names)
    if extra_raw:
        for name, raw in extra_raw.items():
            aligned = raw.reindex(index=panel.dates, columns=panel.tickers)
            out[name] = cross_sectional_score(aligned, min_names=min_names)
    return out
