# factorlab

Cross-sectional equity factor research with the statistics done properly.
factorlab constructs candidate alpha factors from daily OHLCV panels, measures
their predictive power with Spearman information coefficients and Fama-MacBeth
regressions (both with Newey-West standard errors), controls for multiple
testing with Benjamini-Hochberg FDR and the Deflated Sharpe Ratio, and
evaluates everything out-of-sample with a cost-aware walk-forward long-short
backtest. A seeded synthetic market with a planted premium makes the entire
pipeline runnable offline and testable against known ground truth.

This is research tooling, not investment advice. Nothing here is a
recommendation to trade anything.

## Quick start

```bash
uv sync                     # deps: numpy, pandas, scipy, matplotlib
uv run pytest               # full offline test suite
uv run factorlab demo       # seeded synthetic pipeline -> reports/demo/
```

For real data (optional, network required):

```bash
uv sync --extra live        # adds yfinance
uv run factorlab run --tickers AAPL,MSFT,GOOG,AMZN,META,NVDA,JPM,XOM,JNJ,PG,KO,WMT \
    --start 2015-01-01 --out reports/run
```

Library use:

```python
from factorlab import make_market, compute_factors, fama_macbeth, ic_table

market = make_market(seed=42)
factors = compute_factors(market.panel, extra_raw=market.placebos)
fwd = market.panel.forward_returns(21)
print(ic_table(factors, fwd, h=21))
print(fama_macbeth(factors, fwd, lag=21).summary)
```

## Factors

All factors use data up to and including the observation date t only, are
winsorized at the 1st/99th cross-sectional percentiles, then z-scored per
date (dates with fewer than 10 valid names are dropped). Each factor is
signed so a higher value means a higher expected return under the standard
premium.

| Factor | Definition |
|---|---|
| momentum | 12-1 momentum: 252d return skipping the most recent 21d |
| reversal | short-term reversal: negative 21d return |
| low_vol | negative 252d realized daily-return volatility |
| illiquidity | Amihud: mean \|ret\|/dollar-volume over 63d (illiquidity premium positive) |

Forward h-day returns (default h = 21) are stored aligned at date t as
close[t+h]/close[t] − 1: the factor at t predicts the return over (t, t+h].

## Methodology — what each statistic is, and why it is there

**Newey-West (HAC) t-statistics, lag = h.** Daily observations of an h-day
forward return overlap on h−1 days, which mechanically induces an MA(h−1)
autocorrelation in the IC series and in the Fama-MacBeth slope series. A
naive iid standard error would understate the true sampling error by roughly
√h and manufacture significance. Both the IC mean tests and the FM premium
tests therefore use a Bartlett-kernel long-run variance with lag = h
(implemented from scratch, tested against an independent reference and an
analytic AR(1) long-run variance).

**Spearman IC and IC decay.** The IC at t is the rank correlation between
the factor cross-section and forward returns — rank-based, so monotone but
non-linear predictability counts and outliers don't dominate. The decay
curve (mean IC over horizons 1, 5, 10, 21, 42, 63 days) shows whether the
signal is a short blip or a persistent premium, and which rebalance horizon
it supports.

**Fama-MacBeth regressions.** Per-date cross-sectional OLS of forward
returns on all factor z-scores jointly, so each premium is conditioned on
the other factors — a factor that merely proxies another gets absorbed. The
time series of slopes is averaged; standard errors are Newey-West as above.

**Benjamini-Hochberg FDR (q = 0.05).** Testing a family of factors at
p < 0.05 each guarantees false discoveries as the family grows. BH controls
the expected fraction of false discoveries across the factor family; the
summary table reports BH-adjusted p-values and only calls a factor
significant after adjustment.

**Deflated Sharpe Ratio.** A backtest Sharpe is the maximum over however
many configurations were tried, and the maximum of N noisy numbers is biased
upward. Following Bailey & López de Prado, the DSR is the Probabilistic
Sharpe Ratio evaluated against SR* — the expected maximum Sharpe of N
unskilled trials (Euler-Mascheroni approximation) — with the PSR itself
adjusting for skewness and kurtosis of the return series. At N = 1, SR* = 0
and DSR reduces to PSR(0). The trial-SR variance defaults to the sampling
variance of the SR estimator, (1 + SR²/2)/T, the dispersion N skill-free
trials would show from noise alone.

**Walk-forward evaluation.** Factor selection on the full sample then a
backtest on the same sample is in-sample selection bias. The backtest uses
expanding train windows (minimum 504 trading days) and 126-day test folds:
on each train fold, Fama-MacBeth picks factors with |t| > 2 and fixes their
signs (training regressions only use dates whose forward window ends inside
the train fold); the test fold trades the combined signal ∑ sign(t)·z with
weights computed at t−1 and applied to the t−1 → t return. Test folds are
stitched into one out-of-sample series.

**Costs and turnover.** Daily long-short: equal-weight top decile minus
bottom decile, each side gross 1 (total gross 2), rebalanced to target daily.
Turnover is per-side, turnover_t = ½·∑|w_t − w_{t−1}| ∈ [0, 2], and costs
are 5 bps per side on traded notional: cost_t = 2 × 5 bps × turnover_t.
Both identities (gross − net = cost × traded notional; zero-cost PnL equals
independently recomputed decile spreads) are enforced by tests.

## Demo results

`uv run factorlab demo` runs the full pipeline on a seeded synthetic market
(120 tickers × 2520 days, seed 42) with a persistent per-ticker drift planted
in returns — a structure that 12-1 price momentum genuinely recovers — plus
two pure-noise placebo factors that the pipeline must reject.

![Demo tearsheet](reports/demo/tearsheet.png)

| factor | mean IC | IC IR (ann) | IC NW t | FM premium | FM NW t | BH-adj p | BH significant |
|---|---|---|---|---|---|---|---|
| momentum | 0.077 | 2.70 | 9.69 | 0.0073 | 10.20 | 0.000 | yes |
| reversal | −0.037 | −1.32 | −6.18 | −0.0031 | −5.29 | 0.000 | yes |
| low_vol | 0.004 | 0.09 | 0.31 | 0.0000 | 0.02 | 0.984 | no |
| illiquidity | −0.024 | −0.92 | −3.49 | −0.0001 | −0.18 | 0.984 | no |
| placebo_1 | −0.001 | −0.03 | −0.42 | 0.0001 | 0.85 | 0.591 | no |
| placebo_2 | −0.003 | −0.10 | −1.44 | −0.0003 | −1.67 | 0.190 | no |

The planted momentum premium is recovered (FM t ≈ 10.2, BH-significant);
both placebos are correctly rejected. Reversal shows up significantly
*negative* — in a world with persistent drift, recent losers keep losing, so
the reversal factor prices with the opposite sign; the walk-forward selection
handles this by taking the trained sign. Illiquidity has a raw negative IC
(volume is pure noise in the simulation) but is insignificant in the joint
FM regression once conditioned on momentum. Note fold 1 of the backtest
briefly selects a placebo on a short training window — exactly the selection
noise the walk-forward protocol and the DSR are there to price in.

Out-of-sample backtest (stitched test folds, net of 5 bps/side):

| stat | value |
|---|---|
| Annualized return | 15.68% |
| Annualized vol | 13.48% |
| Sharpe (annualized) | 1.16 |
| Max drawdown | −23.11% |
| Avg daily turnover (per side) | 0.345 |
| OOS days | 2016 |
| DSR (N = 6 trials) | 0.976 |
| PSR(0) / SR* | 0.9995 / 0.0290 |

## Limitations

- The demo results are on a **synthetic market with a deliberately strong
  planted premium**; they demonstrate that the machinery recovers known
  structure, not that these factors earn anything on real data.
- Daily close-to-close prices only: no intraday fills, no slippage model
  beyond the flat per-side cost, and execution at the same close that forms
  the signal's forward return.
- No borrow costs or shorting constraints; the short side is assumed freely
  implementable, which flatters long-short spreads (especially in
  illiquid names).
- Ad-hoc ticker lists passed to `factorlab run` are **survivorship-biased**:
  today's members of an index existed yesterday by construction. Serious use
  requires point-in-time universes.
- Turnover is measured target-to-target at the daily rebalance; intraday
  weight drift is ignored.
- The trial count N fed to the DSR is only as honest as the caller —
  configurations tried and discarded before the code ran cannot be counted.

## License

MIT — see [LICENSE](LICENSE).
