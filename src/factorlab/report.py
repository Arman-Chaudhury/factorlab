"""Tearsheet (matplotlib PNG) and markdown summary for a full pipeline run.

`full_report` orchestrates the whole evaluation — IC table, IC decay,
Fama-MacBeth, BH-FDR across the factor family, walk-forward backtest with
DSR — and writes `tearsheet.png` + `summary.md` into the output directory.
It returns all intermediate objects so callers (CLI, README generation,
tests) can reuse the numbers.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .backtest import BacktestResult, walk_forward_backtest
from .data import PanelData
from .famamacbeth import FMResult, fama_macbeth
from .ic import ic_decay_table, ic_table
from .multiplicity import benjamini_hochberg

# Categorical palette (validated fixed order, light mode) and ink tokens.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#d9d8d4"
SURFACE = "#fcfcfb"


def _style_axis(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def make_tearsheet(
    path: str | Path,
    bt: BacktestResult,
    ic_tab: pd.DataFrame,
    decay: pd.DataFrame,
    fm_summary: pd.DataFrame,
    title: str = "factorlab tearsheet",
) -> Path:
    """Equity + drawdown, mean-IC bars, FM t-stat bars, IC decay lines."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(11, 12), facecolor=SURFACE)
    gs = fig.add_gridspec(
        4, 2, height_ratios=[1.5, 0.8, 1.1, 1.1], hspace=0.55, wspace=0.28,
        left=0.08, right=0.97, top=0.94, bottom=0.05,
    )

    # --- equity curve (stitched OOS, net of costs) ---
    ax = fig.add_subplot(gs[0, :])
    _style_axis(ax)
    equity = (1.0 + bt.net_returns).cumprod()
    ax.plot(equity.index, equity.values, color=SERIES[0], linewidth=1.8)
    ax.set_title("Out-of-sample equity (net of costs, stitched test folds)",
                 fontsize=10, color=INK, loc="left")
    ax.set_ylabel("Growth of $1", fontsize=8, color=INK_2)

    # --- drawdown ---
    ax = fig.add_subplot(gs[1, :])
    _style_axis(ax)
    dd = equity / equity.cummax() - 1.0
    ax.fill_between(dd.index, dd.values, 0.0, color=INK_2, alpha=0.25, linewidth=0)
    ax.plot(dd.index, dd.values, color=INK_2, linewidth=1.0)
    ax.set_title("Drawdown", fontsize=10, color=INK, loc="left")
    ax.set_ylabel("Drawdown", fontsize=8, color=INK_2)

    # --- mean IC bars ---
    ax = fig.add_subplot(gs[2, 0])
    _style_axis(ax)
    names = list(ic_tab.index)
    vals = ic_tab["mean_ic"].to_numpy(float)
    xs = np.arange(len(names))
    ax.bar(xs, vals, width=0.62, color=SERIES[0])
    ax.axhline(0.0, color=GRID, linewidth=0.8)
    for x, v in zip(xs, vals):
        ax.annotate(f"{v:.3f}", (x, v), textcoords="offset points",
                    xytext=(0, 4 if v >= 0 else -11), ha="center",
                    fontsize=7, color=INK_2)
    ax.set_xticks(xs, names, rotation=30, ha="right")
    ax.set_title("Mean IC (Spearman, h=21d forward)", fontsize=10, color=INK, loc="left")

    # --- FM t-stat bars ---
    ax = fig.add_subplot(gs[2, 1])
    _style_axis(ax)
    fm_f = fm_summary.drop(index="intercept", errors="ignore")
    tvals = fm_f["tstat"].to_numpy(float)
    xs = np.arange(len(fm_f.index))
    ax.bar(xs, tvals, width=0.62, color=SERIES[0])
    ax.axhline(0.0, color=GRID, linewidth=0.8)
    for y in (2.0, -2.0):
        ax.axhline(y, color=INK_2, linewidth=0.9, linestyle="--")
    ax.annotate("|t| = 2", (len(xs) - 0.5, 2.0), fontsize=7, color=INK_2,
                textcoords="offset points", xytext=(0, 3), ha="right")
    for x, v in zip(xs, tvals):
        ax.annotate(f"{v:.1f}", (x, v), textcoords="offset points",
                    xytext=(0, 4 if v >= 0 else -11), ha="center",
                    fontsize=7, color=INK_2)
    ax.set_xticks(xs, list(fm_f.index), rotation=30, ha="right")
    ax.set_title("Fama-MacBeth t-statistics (Newey-West, lag=h)",
                 fontsize=10, color=INK, loc="left")

    # --- IC decay lines ---
    ax = fig.add_subplot(gs[3, :])
    _style_axis(ax)
    label_top = set(decay.abs().max().nlargest(min(3, decay.shape[1])).index)
    for i, col in enumerate(decay.columns):
        color = SERIES[i % len(SERIES)]
        ax.plot(decay.index, decay[col], color=color, linewidth=1.8,
                marker="o", markersize=4, label=col)
        if col in label_top:
            ax.annotate(col, (decay.index[-1], decay[col].iloc[-1]),
                        textcoords="offset points", xytext=(6, 0),
                        fontsize=8, color=INK, va="center")
    ax.axhline(0.0, color=GRID, linewidth=0.8)
    ax.margins(x=0.06)
    ax.legend(fontsize=8, frameon=False, ncols=2,
              labelcolor=INK_2, loc="upper left")
    ax.set_title("IC decay: mean IC by forward horizon (days)",
                 fontsize=10, color=INK, loc="left")
    ax.set_xlabel("Forward horizon (trading days)", fontsize=8, color=INK_2)
    ax.set_xticks(list(decay.index))

    fig.suptitle(title, fontsize=13, color=INK, x=0.08, ha="left")
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def _md_table(df: pd.DataFrame, float_fmt: str = "{:.4f}") -> str:
    def fmt(v):
        if isinstance(v, (bool, np.bool_)):
            return "yes" if v else "no"
        if isinstance(v, (float, np.floating)):
            return "—" if not np.isfinite(v) else float_fmt.format(v)
        return str(v)

    header = "| " + " | ".join([""] + [str(c) for c in df.columns]) + " |"
    sep = "|" + "---|" * (len(df.columns) + 1)
    rows = [
        "| " + " | ".join([str(idx)] + [fmt(v) for v in row]) + " |"
        for idx, row in df.iterrows()
    ]
    return "\n".join([header, sep, *rows])


def write_summary(
    path: str | Path,
    factor_table: pd.DataFrame,
    bt: BacktestResult,
    h: int,
    q: float,
    title: str = "factorlab summary",
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    s = bt.stats
    d = bt.dsr

    lines = [f"# {title}", ""]
    lines += [
        f"Forward-return horizon h = {h} trading days. IC t-stats and "
        f"Fama-MacBeth standard errors are Newey-West (Bartlett kernel, lag = h). "
        f"Benjamini-Hochberg FDR at q = {q:.2f} across the factor family.",
        "",
        "## Factor family",
        "",
        _md_table(factor_table),
        "",
        "## Walk-forward backtest (stitched out-of-sample, net of costs)",
        "",
        "| stat | value |",
        "|---|---|",
        f"| Annualized return | {s['ann_return']:.2%} |",
        f"| Annualized vol | {s['ann_vol']:.2%} |",
        f"| Sharpe (annualized) | {s['sharpe']:.2f} |",
        f"| Max drawdown | {s['max_drawdown']:.2%} |",
        f"| Avg daily turnover (per side) | {s['avg_turnover']:.3f} |",
        f"| OOS days | {s['n_days']} |",
        "",
        "## Deflated Sharpe Ratio",
        "",
        "| stat | value |",
        "|---|---|",
        f"| Observed SR (daily, non-annualized) | {d.sr:.4f} |",
        f"| Trials N | {d.n_trials} |",
        f"| Expected max SR under N trials (SR*) | {d.sr_star:.4f} |",
        f"| PSR(0) | {d.psr0:.4f} |",
        f"| DSR = PSR(SR*) | {d.dsr:.4f} |",
        f"| Return skew / kurtosis | {d.skew:.2f} / {d.kurt:.2f} |",
        "",
        "## Fold selections",
        "",
    ]
    for i, f in enumerate(bt.folds, 1):
        sel = ", ".join(f"{k}({'+' if v > 0 else '-'})" for k, v in f.selected.items()) or "none (flat)"
        lines.append(
            f"- fold {i}: test {f.test_start.date()} → {f.test_end.date()}, selected: {sel}"
        )
    lines.append("")
    path.write_text("\n".join(lines))
    return path


def full_report(
    outdir: str | Path,
    panel: PanelData,
    factors: dict[str, pd.DataFrame],
    h: int = 21,
    q: float = 0.05,
    n_trials: int | None = None,
    min_names: int = 10,
    title: str = "factorlab",
    backtest_kwargs: dict | None = None,
) -> dict:
    """Run IC + FM + BH + walk-forward backtest, write tearsheet and summary."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    fwd = panel.forward_returns(h)
    ic_tab = ic_table(factors, fwd, h=h, min_names=min_names)
    decay = ic_decay_table(factors, panel, min_names=min_names)
    fm: FMResult = fama_macbeth(factors, fwd, lag=h, min_names=min_names)

    fm_f = fm.summary.drop(index="intercept")
    reject, p_bh = benjamini_hochberg(fm_f["pvalue"], q=q)

    factor_table = pd.DataFrame(
        {
            "mean IC": ic_tab["mean_ic"],
            "IC IR (ann)": ic_tab["ic_ir_ann"],
            "IC NW t": ic_tab["nw_tstat"],
            "FM premium": fm_f["premium"],
            "FM NW t": fm_f["tstat"],
            "FM p": fm_f["pvalue"],
            "BH-adj p": p_bh,
            "BH significant": reject,
        }
    )

    bt = walk_forward_backtest(
        panel,
        factors,
        h=h,
        min_names=min_names,
        n_trials=n_trials,
        **(backtest_kwargs or {}),
    )

    tearsheet = make_tearsheet(
        outdir / "tearsheet.png", bt, ic_tab, decay, fm.summary,
        title=f"{title} — walk-forward tearsheet",
    )
    summary = write_summary(
        outdir / "summary.md", factor_table, bt, h=h, q=q,
        title=f"{title} summary",
    )
    return dict(
        ic_table=ic_tab,
        decay=decay,
        fm=fm,
        factor_table=factor_table,
        backtest=bt,
        tearsheet_path=tearsheet,
        summary_path=summary,
    )
