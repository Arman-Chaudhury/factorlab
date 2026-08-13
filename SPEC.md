# factorlab — Build Specification

Cross-sectional equity factor research framework: construct candidate alpha
factors, measure their predictive power with proper statistics, and evaluate
them out-of-sample with a cost-aware long-short backtest. The point is
research methodology, not a trading bot — every number the pipeline reports
comes with a standard error, and every evaluation is walk-forward.

## Goals

1. **Factor construction** from daily OHLCV panels: momentum (12-1),
   short-term reversal (21d), low-volatility (252d), and a liquidity proxy
   (Amihud illiquidity). Cross-sectional z-scoring with winsorization.
2. **Predictive-power analysis**: daily Spearman rank information
   coefficients (IC) against forward returns, IC decay curves across
   horizons, and Newey-West t-statistics on the IC series.
3. **Fama-MacBeth regressions**: per-period cross-sectional OLS of forward
   returns on factor exposures; time-series means of the slope estimates
   with Newey-West (HAC) standard errors.
4. **Multiple-testing honesty**: Benjamini-Hochberg FDR control across the
   factor family, and the Deflated Sharpe Ratio (Bailey & López de Prado)
   applied to backtest Sharpes to account for the number of trials.
5. **Walk-forward evaluation**: expanding-window splits; factor signs
   fixed on train, evaluated only on test. Long-short decile portfolios with
   per-side transaction costs and turnover tracking.
6. **Reproducibility**: a seeded synthetic-market generator (cross-sectional
   factor structure planted in returns) so the entire pipeline runs offline
   and its statistics are testable against known ground truth.

## Non-goals

Live trading, intraday data, ML models (the framework should accept them
later as factor generators, but v1 is deliberately linear and inspectable).

## Package layout

```
factorlab/
├── pyproject.toml           # uv-managed; deps: numpy, pandas, scipy, matplotlib
├── SPEC.md                  # this document
├── README.md                # methodology + results + usage
├── src/factorlab/
│   ├── __init__.py
│   ├── data.py              # PanelData container; yfinance loader (optional extra); CSV cache
│   ├── synthetic.py         # seeded synthetic market with planted factors
│   ├── factors.py           # factor definitions + cross-sectional scoring
│   ├── ic.py                # Spearman IC series, IC decay, HAC t-stats
│   ├── famamacbeth.py       # per-period cross-sectional OLS + NW means
│   ├── multiplicity.py      # Benjamini-Hochberg FDR; Deflated Sharpe Ratio
│   ├── backtest.py          # walk-forward long-short decile backtest
│   ├── report.py            # matplotlib tearsheet + markdown summary
│   └── cli.py               # `factorlab demo` / `factorlab run`
└── tests/                   # pytest, synthetic-data only (no network)
```

## Data model

`PanelData`: wide DataFrames indexed by trading date, columns = tickers,
fields `close` and `volume` (adjusted). All downstream code consumes
`PanelData`; the yfinance loader and the synthetic generator both produce
it. Forward returns are computed once and aligned so that the factor value
at date t predicts the return over (t, t+h] — no lookahead anywhere.

## Statistical methodology (the load-bearing details)

- **Winsorization** at the 1st/99th cross-sectional percentiles before
  z-scoring; z-scores are per-date cross-sectional.
- **IC**: Spearman rank correlation between factor at t and forward h-day
  return, per date → an IC time series. Report mean IC, IC IR, and a t-stat
  using Newey-West with lag = h (overlapping horizons induce MA(h-1)
  autocorrelation in the IC series).
- **Fama-MacBeth**: at each date, OLS of forward returns on all factor
  z-scores jointly (multivariate, so each factor is conditioned on the
  others). The slope time series is averaged; SEs are HAC (Bartlett kernel,
  lag = h).
- **BH-FDR** at q = 0.05 across the factor-family t-tests.
- **Deflated Sharpe Ratio**: probabilistic Sharpe ratio evaluated against a
  benchmark SR derived from the number of trials and the variance of trial
  Sharpes, using skewness/kurtosis of the strategy returns.
- **Backtest**: expanding walk-forward (min 2y train, 6m test folds). On
  train: keep factors whose FM |t| > 2 and take the sign. On test:
  equal-weight top decile minus bottom decile by the combined signal,
  cost = 5 bps per side applied to turnover. Report net Sharpe, max
  drawdown, annualized return/vol, average turnover — test folds only,
  stitched into one out-of-sample series.

## Synthetic market (what makes this testable)

Seeded generator: N tickers × T days. Daily returns = β·f_mkt + λ·(planted
exposure) + idiosyncratic noise, with λ configurable (including 0 for
placebo studies). Prices integrate returns; volumes lognormal. Ground truth
known ⇒ tests assert the pipeline *recovers* the planted premium and
*rejects* placebo factors.

## Tests (pytest, all offline)

1. Planted-factor recovery: mean IC > 0 and FM t-stat > 2 for the planted
   factor; placebo factor |t| small; BH keeps the true one, kills placebos.
2. No-lookahead: forward-return alignment is exactly h days ahead; factor
   values at t are computable from data ≤ t only.
3. Newey-West: on an autocorrelated series, NW SE > naive SE and matches a
   reference implementation within tolerance.
4. Deflated Sharpe: DSR decreases monotonically in the number of trials;
   reduces to PSR at 1 trial.
5. Backtest accounting: with zero costs, the stitched PnL equals
   independently recomputed decile-spread returns; turnover ∈ [0, 2];
   costs reduce PnL by exactly cost × turnover.
6. Winsorize/z-score invariants: per-date mean ≈ 0, std ≈ 1, bounds
   respected, NaN-safe.

## CLI

- `factorlab demo` — full pipeline on the synthetic market; writes
  `reports/demo/` (tearsheet PNG + `summary.md` with the stats tables).
- `factorlab run --tickers AAPL,MSFT,... --start 2015-01-01` — same on
  real data via yfinance (optional `[live]` extra).

## Acceptance

`uv run pytest` green; `uv run factorlab demo` produces the report end to
end; README shows the demo tearsheet and explains every statistic reported.
