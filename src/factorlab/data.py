"""Panel data container and loaders.

`PanelData` holds wide DataFrames (rows = trading dates, columns = tickers)
for adjusted close and volume. Everything downstream — factor construction,
IC analysis, Fama-MacBeth, the backtest — consumes this one container, so the
yfinance loader and the synthetic generator are interchangeable.

Forward returns are aligned at the *observation* date: the value stored at
date t is close[t+h] / close[t] - 1, i.e. the return over (t, t+h]. Factor
values at t therefore predict strictly future prices; nothing at t uses data
after t.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass
class PanelData:
    """Wide panel of adjusted close and volume, dates x tickers."""

    close: pd.DataFrame
    volume: pd.DataFrame

    def __post_init__(self) -> None:
        if not self.close.index.equals(self.volume.index):
            raise ValueError("close and volume must share the same date index")
        if list(self.close.columns) != list(self.volume.columns):
            raise ValueError("close and volume must share the same tickers")
        if not self.close.index.is_monotonic_increasing:
            self.close = self.close.sort_index()
            self.volume = self.volume.sort_index()

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.close.index

    @property
    def tickers(self) -> list[str]:
        return list(self.close.columns)

    @property
    def n_dates(self) -> int:
        return len(self.close.index)

    @property
    def n_tickers(self) -> int:
        return len(self.close.columns)

    def returns(self) -> pd.DataFrame:
        """Daily simple returns close[t]/close[t-1] - 1, aligned at t."""
        return self.close.pct_change(fill_method=None)

    def forward_returns(self, h: int = 21) -> pd.DataFrame:
        """h-day forward simple return close[t+h]/close[t] - 1, aligned at t.

        The last h rows are NaN by construction. A factor observed at t may
        be paired with this frame at t without lookahead: the factor uses
        data <= t, the return covers (t, t+h].
        """
        if h < 1:
            raise ValueError("h must be >= 1")
        return self.close.shift(-h) / self.close - 1.0

    def dollar_volume(self) -> pd.DataFrame:
        """Close times share volume — the Amihud denominator."""
        return self.close * self.volume

    # ------------------------------------------------------------------ #
    # CSV cache
    # ------------------------------------------------------------------ #

    def to_csv(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.close.to_csv(directory / "close.csv")
        self.volume.to_csv(directory / "volume.csv")

    @classmethod
    def from_csv(cls, directory: str | Path) -> "PanelData":
        directory = Path(directory)
        close = pd.read_csv(directory / "close.csv", index_col=0, parse_dates=True)
        volume = pd.read_csv(directory / "volume.csv", index_col=0, parse_dates=True)
        return cls(close=close, volume=volume)


def load_yfinance(
    tickers: list[str],
    start: str,
    end: str | None = None,
    cache_dir: str | Path | None = None,
) -> PanelData:
    """Download an adjusted OHLCV panel via yfinance (optional [live] extra).

    yfinance is imported lazily so the package works offline without it.
    If cache_dir is given and contains a cached panel, the cache is used and
    no network call is made.
    """
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        if (cache_dir / "close.csv").exists() and (cache_dir / "volume.csv").exists():
            return PanelData.from_csv(cache_dir)

    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise ImportError(
            "yfinance is required for live data; install with "
            "`uv sync --extra live` or `pip install factorlab[live]`"
        ) from exc

    raw = yf.download(
        tickers=tickers,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        group_by="column",
    )
    if raw is None or len(raw) == 0:
        raise RuntimeError("yfinance returned no data")

    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"].copy()
        volume = raw["Volume"].copy()
    else:  # single ticker: flat columns
        close = raw[["Close"]].copy()
        close.columns = [tickers[0]]
        volume = raw[["Volume"]].copy()
        volume.columns = [tickers[0]]

    close = close.sort_index().astype(float)
    volume = volume.reindex(close.index).astype(float)
    panel = PanelData(close=close, volume=volume)
    if cache_dir is not None:
        panel.to_csv(cache_dir)
    return panel
