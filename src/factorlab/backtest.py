"""Expanding walk-forward long-short decile backtest.

Protocol (all selection decisions use train data only):

  * Folds: expanding window; minimum train length 504 trading days (~2y),
    test folds of 126 days (~6m), stitched into one out-of-sample series.
  * On each train fold: Fama-MacBeth on h-day forward returns, restricted
    to dates whose forward window ends inside the train fold (no leakage
    into test). Keep factors with |t| > 2; the combined signal is
    sum(sign(t) * zscore) over the kept factors.
  * On test: daily long-short portfolio — equal-weight long the top decile
    of the combined signal, short the bottom decile, each side of gross 1
    (total gross 2). The signal computed at t-1 (data <= t-1 only) sets the
    weights that earn the close-to-close return from t-1 to t.

Accounting conventions (tested as identities):

  * Positions are rebalanced to target weights daily; turnover is measured
    target-to-target (intraday drift between rebalances is ignored).
  * turnover_t = 0.5 * sum_i |w_t,i - w_{t-1},i|  (per-side convention,
    in [0, 2] for a gross-2 long-short book; 1.0 = one full side turned
    over).
  * cost_t = 2 * cost_per_side * turnover_t = cost_per_side * sum|dw| —
    every unit of traded notional pays cost_per_side.
  * net_t = gross_t - cost_t, where gross_t = sum_i w_{t-1 signal, i} *
    (close_t/close_{t-1} - 1)_i.

The stitched OOS net series is scored with annualized return/vol/Sharpe,
max drawdown, average turnover, and a Deflated Sharpe Ratio with N = the
number of factor configurations tried.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import PanelData
from .famamacbeth import fama_macbeth
from .multiplicity import DSRResult, deflated_sharpe_ratio

TRADING_DAYS = 252


@dataclass
class FoldInfo:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    tstats: dict[str, float]
    selected: dict[str, int]  # factor -> sign(+1/-1); empty = flat fold


@dataclass
class BacktestResult:
    net_returns: pd.Series
    gross_returns: pd.Series
    turnover: pd.Series
    weights: pd.DataFrame  # weights applied on each test date
    folds: list[FoldInfo] = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    dsr: DSRResult | None = None


def decile_weights(values: np.ndarray, top_frac: float = 0.1, min_names: int = 10) -> np.ndarray:
    """Equal-weight top-decile-minus-bottom-decile weights for one date.

    +1/n_side on the top decile, -1/n_side on the bottom; each side sums to
    1 in absolute value. All zeros if fewer than min_names valid values.
    """
    w = np.zeros(values.shape[0])
    valid = np.where(~np.isnan(values))[0]
    n = valid.size
    if n < min_names:
        return w
    n_side = max(1, int(n * top_frac))
    order = valid[np.argsort(values[valid], kind="stable")]
    w[order[-n_side:]] = 1.0 / n_side
    w[order[:n_side]] = -1.0 / n_side
    return w


def walk_forward_backtest(
    panel: PanelData,
    factors: dict[str, pd.DataFrame],
    h: int = 21,
    min_train: int = 504,
    test_len: int = 126,
    cost_per_side: float = 5e-4,
    top_frac: float = 0.1,
    tstat_threshold: float = 2.0,
    min_names: int = 10,
    n_trials: int | None = None,
) -> BacktestResult:
    """Run the expanding walk-forward backtest; see module docstring."""
    dates = panel.dates
    T = len(dates)
    if T <= min_train + 1:
        raise ValueError("panel too short for the requested min_train")
    tickers = panel.tickers
    r1 = panel.close.pct_change(fill_method=None).to_numpy(float)
    fwd_h = panel.forward_returns(h)
    factor_arrays = {
        name: f.reindex(index=dates, columns=tickers) for name, f in factors.items()
    }

    net, gross, turno, wrows, test_dates = [], [], [], [], []
    folds: list[FoldInfo] = []
    w_prev = np.zeros(len(tickers))

    for start in range(min_train, T, test_len):
        stop = min(start + test_len, T)
        # ---- train: FM restricted so forward windows end inside train ----
        fm_end = start - h
        selected: dict[str, int] = {}
        tstats: dict[str, float] = {}
        if fm_end > min_names:
            train_slice = slice(0, fm_end)
            fm = fama_macbeth(
                {n: f.iloc[train_slice] for n, f in factor_arrays.items()},
                fwd_h.iloc[train_slice],
                lag=h,
                min_names=min_names,
            )
            for name in factors:
                t = float(fm.summary.loc[name, "tstat"])
                tstats[name] = t
                if np.isfinite(t) and abs(t) > tstat_threshold:
                    selected[name] = 1 if t > 0 else -1

        # ---- combined signal on the signal dates (t-1 for each test t) ----
        if selected:
            sig = sum(
                sign * factor_arrays[name].iloc[start - 1 : stop - 1].to_numpy(float)
                for name, sign in selected.items()
            )
        else:
            sig = np.full((stop - start, len(tickers)), np.nan)

        # ---- daily accounting over the test fold ----
        for j, p in enumerate(range(start, stop)):
            if selected:
                w = decile_weights(sig[j], top_frac=top_frac, min_names=min_names)
            else:
                w = np.zeros(len(tickers))
            ret_today = np.nan_to_num(r1[p], nan=0.0)
            g = float(w @ ret_today)
            to = 0.5 * float(np.abs(w - w_prev).sum())
            c = 2.0 * cost_per_side * to
            gross.append(g)
            net.append(g - c)
            turno.append(to)
            wrows.append(w)
            test_dates.append(dates[p])
            w_prev = w

        folds.append(
            FoldInfo(
                train_start=dates[0],
                train_end=dates[start - 1],
                test_start=dates[start],
                test_end=dates[stop - 1],
                tstats=tstats,
                selected=selected,
            )
        )

    idx = pd.DatetimeIndex(test_dates)
    net_s = pd.Series(net, index=idx, name="net")
    gross_s = pd.Series(gross, index=idx, name="gross")
    turno_s = pd.Series(turno, index=idx, name="turnover")
    weights = pd.DataFrame(wrows, index=idx, columns=tickers)

    stats = compute_stats(net_s, turno_s)
    n_trials = n_trials if n_trials is not None else len(factors)
    dsr = deflated_sharpe_ratio(net_s.to_numpy(), n_trials=n_trials)

    return BacktestResult(
        net_returns=net_s,
        gross_returns=gross_s,
        turnover=turno_s,
        weights=weights,
        folds=folds,
        stats=stats,
        dsr=dsr,
    )


def compute_stats(net: pd.Series, turnover: pd.Series) -> dict:
    r = net.to_numpy(float)
    mean, std = r.mean(), r.std(ddof=1)
    equity = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(equity)
    max_dd = float((equity / peak - 1.0).min()) if r.size else np.nan
    return dict(
        ann_return=float(mean * TRADING_DAYS),
        ann_vol=float(std * np.sqrt(TRADING_DAYS)),
        sharpe=float(mean / std * np.sqrt(TRADING_DAYS)) if std > 0 else np.nan,
        max_drawdown=max_dd,
        avg_turnover=float(turnover.mean()),
        n_days=int(r.size),
    )
