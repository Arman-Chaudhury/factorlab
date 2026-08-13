"""factorlab — cross-sectional equity factor research with honest statistics.

Construct candidate alpha factors from daily OHLCV panels, measure their
predictive power (Spearman ICs, Fama-MacBeth premia) with Newey-West
standard errors, control for multiple testing (Benjamini-Hochberg FDR,
Deflated Sharpe Ratio), and evaluate out-of-sample with a cost-aware
walk-forward long-short backtest.
"""

__version__ = "0.1.0"

from .backtest import BacktestResult, walk_forward_backtest
from .data import PanelData, load_yfinance
from .factors import compute_factors, cross_sectional_score
from .famamacbeth import FMResult, fama_macbeth, newey_west_se, nw_mean_test
from .ic import ic_decay_table, ic_series, ic_summary, ic_table
from .multiplicity import (
    DSRResult,
    benjamini_hochberg,
    deflated_sharpe_ratio,
    expected_max_sharpe,
    probabilistic_sharpe_ratio,
    sharpe_ratio,
)
from .synthetic import SyntheticMarket, make_market

__all__ = [
    "BacktestResult",
    "DSRResult",
    "FMResult",
    "PanelData",
    "SyntheticMarket",
    "__version__",
    "benjamini_hochberg",
    "compute_factors",
    "cross_sectional_score",
    "deflated_sharpe_ratio",
    "expected_max_sharpe",
    "fama_macbeth",
    "ic_decay_table",
    "ic_series",
    "ic_summary",
    "ic_table",
    "load_yfinance",
    "make_market",
    "newey_west_se",
    "nw_mean_test",
    "probabilistic_sharpe_ratio",
    "sharpe_ratio",
    "walk_forward_backtest",
]
