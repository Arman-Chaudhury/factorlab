"""Seeded synthetic market with a planted, momentum-recoverable premium.

Return-generating process for ticker i on day t:

    r[i, t] = mu[i, t] + beta[i] * f_mkt[t] + eps[i, t]

where mu is a *persistent per-ticker drift* following a slow AR(1)

    mu[i, t] = rho * mu[i, t-1] + sqrt(1 - rho^2) * s * eta[i, t]

with stationary cross-sectional std s scaled by `momentum_premium`. Because
the drift is persistent, tickers with high past returns also have high
expected future returns — exactly the structure a price-momentum factor
recovers from prices alone. Setting momentum_premium=0 yields a placebo
world with no cross-sectional predictability.

The generator also exposes:
  * `true_factor` — the latent drift path (dates x tickers), so tests can
    run clean recovery on the exact planted exposure;
  * `placebos` — pure-noise factor panels, independent of returns, that a
    correct pipeline must reject.

Everything is driven by one seeded numpy Generator: same seed, same market.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import PanelData


@dataclass
class SyntheticMarket:
    panel: PanelData
    true_factor: pd.DataFrame  # latent drift, dates x tickers
    placebos: dict[str, pd.DataFrame]
    beta: pd.Series
    params: dict = field(default_factory=dict)


def make_market(
    n_tickers: int = 120,
    n_days: int = 2520,
    seed: int = 42,
    momentum_premium: float = 1.0,
    drift_vol: float = 8e-4,
    drift_persistence: float = 0.998,
    market_vol: float = 0.01,
    idio_vol: float = 0.02,
    n_placebos: int = 2,
    start: str = "2015-01-02",
) -> SyntheticMarket:
    """Generate a seeded synthetic market.

    drift_vol is the stationary cross-sectional std of the daily drift when
    momentum_premium=1 (8e-4/day ~ 20% annualized dispersion in expected
    returns — deliberately strong so the planted premium is recoverable
    with high power in tests). drift_persistence=0.998 gives a half-life
    of roughly 350 trading days: slow mean reversion, so 12-1 momentum
    ranks track the latent drift.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, periods=n_days)
    tickers = [f"SYN{i:03d}" for i in range(n_tickers)]

    rho = float(drift_persistence)
    s = float(drift_vol) * float(momentum_premium)

    # Latent drift paths: stationary AR(1) per ticker.
    mu = np.empty((n_days, n_tickers))
    mu[0] = rng.standard_normal(n_tickers) * s
    innov_scale = s * np.sqrt(max(0.0, 1.0 - rho * rho))
    shocks = rng.standard_normal((n_days - 1, n_tickers)) * innov_scale
    for t in range(1, n_days):
        mu[t] = rho * mu[t - 1] + shocks[t - 1]

    beta = 1.0 + 0.3 * rng.standard_normal(n_tickers)
    f_mkt = rng.standard_normal(n_days) * market_vol
    eps = rng.standard_normal((n_days, n_tickers)) * idio_vol

    rets = mu + np.outer(f_mkt, beta) + eps

    p0 = rng.uniform(20.0, 200.0, size=n_tickers)
    close = p0 * np.cumprod(1.0 + rets, axis=0)

    # Lognormal volumes: persistent per-ticker level times daily noise.
    base_log_vol = rng.normal(13.0, 1.0, size=n_tickers)
    vol_noise = rng.normal(0.0, 0.5, size=(n_days, n_tickers))
    volume = np.exp(base_log_vol[None, :] + vol_noise)

    close_df = pd.DataFrame(close, index=dates, columns=tickers)
    volume_df = pd.DataFrame(volume, index=dates, columns=tickers)
    panel = PanelData(close=close_df, volume=volume_df)

    true_factor = pd.DataFrame(mu, index=dates, columns=tickers)
    placebos = {
        f"placebo_{k + 1}": pd.DataFrame(
            rng.standard_normal((n_days, n_tickers)), index=dates, columns=tickers
        )
        for k in range(n_placebos)
    }

    params = dict(
        n_tickers=n_tickers,
        n_days=n_days,
        seed=seed,
        momentum_premium=momentum_premium,
        drift_vol=drift_vol,
        drift_persistence=drift_persistence,
        market_vol=market_vol,
        idio_vol=idio_vol,
        n_placebos=n_placebos,
    )
    return SyntheticMarket(
        panel=panel,
        true_factor=true_factor,
        placebos=placebos,
        beta=pd.Series(beta, index=tickers, name="beta"),
        params=params,
    )
