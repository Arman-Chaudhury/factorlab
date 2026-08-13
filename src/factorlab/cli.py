"""Command-line interface: `factorlab demo` and `factorlab run`.

demo — full pipeline on the seeded synthetic market, fully offline; writes
       reports/demo/tearsheet.png and reports/demo/summary.md.
run  — same pipeline on real daily data via yfinance (requires the [live]
       extra); ad-hoc ticker lists carry survivorship bias, see README.
"""

from __future__ import annotations

import argparse
import sys

from . import __version__


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--horizon", type=int, default=21, help="forward-return horizon h in trading days (default 21)")
    p.add_argument("--min-names", type=int, default=10, help="minimum cross-sectional count per date (default 10)")
    p.add_argument("--q", type=float, default=0.05, help="BH FDR level (default 0.05)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="factorlab",
        description="Cross-sectional factor research: ICs, Fama-MacBeth, multiplicity control, walk-forward backtests.",
    )
    parser.add_argument("--version", action="version", version=f"factorlab {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="run the full pipeline on the seeded synthetic market (offline)")
    demo.add_argument("--out", default="reports/demo", help="output directory (default reports/demo)")
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--tickers", type=int, default=120, help="number of synthetic tickers")
    demo.add_argument("--days", type=int, default=2520, help="number of trading days")
    demo.add_argument("--premium", type=float, default=1.0, help="planted momentum premium scale (0 = placebo world)")
    _add_common(demo)

    run = sub.add_parser("run", help="run the pipeline on real data via yfinance (requires [live] extra)")
    run.add_argument("--tickers", required=True, help="comma-separated tickers, e.g. AAPL,MSFT,GOOG,...")
    run.add_argument("--start", required=True, help="start date, e.g. 2015-01-01")
    run.add_argument("--end", default=None, help="end date (default: today)")
    run.add_argument("--out", default="reports/run", help="output directory (default reports/run)")
    run.add_argument("--cache-dir", default=None, help="CSV cache directory (reused if populated)")
    _add_common(run)

    return parser


def _print_headline(result: dict) -> None:
    bt = result["backtest"]
    s, d = bt.stats, bt.dsr
    print("\nFactor family:")
    with_cols = result["factor_table"][["mean IC", "IC NW t", "FM NW t", "BH significant"]]
    print(with_cols.to_string(float_format=lambda v: f"{v: .3f}"))
    print(
        f"\nOOS: ann return {s['ann_return']:.2%}, vol {s['ann_vol']:.2%}, "
        f"Sharpe {s['sharpe']:.2f}, maxDD {s['max_drawdown']:.2%}, "
        f"avg turnover {s['avg_turnover']:.3f}"
    )
    print(f"DSR: {d.dsr:.4f} (PSR0 {d.psr0:.4f}, SR* {d.sr_star:.4f}, N={d.n_trials})")
    print(f"\nWrote {result['tearsheet_path']} and {result['summary_path']}")


def cmd_demo(args: argparse.Namespace) -> int:
    from .factors import compute_factors
    from .report import full_report
    from .synthetic import make_market

    market = make_market(
        n_tickers=args.tickers,
        n_days=args.days,
        seed=args.seed,
        momentum_premium=args.premium,
    )
    factors = compute_factors(
        market.panel, min_names=args.min_names, extra_raw=market.placebos
    )
    result = full_report(
        args.out,
        market.panel,
        factors,
        h=args.horizon,
        q=args.q,
        n_trials=len(factors),
        min_names=args.min_names,
        title="factorlab demo (synthetic market)",
    )
    _print_headline(result)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from .data import load_yfinance
    from .factors import compute_factors
    from .report import full_report

    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    panel = load_yfinance(tickers, start=args.start, end=args.end, cache_dir=args.cache_dir)
    factors = compute_factors(panel, min_names=args.min_names)
    result = full_report(
        args.out,
        panel,
        factors,
        h=args.horizon,
        q=args.q,
        n_trials=len(factors),
        min_names=args.min_names,
        title=f"factorlab run ({len(tickers)} tickers)",
    )
    _print_headline(result)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "demo":
        return cmd_demo(args)
    if args.command == "run":
        return cmd_run(args)
    return 2  # pragma: no cover


if __name__ == "__main__":
    sys.exit(main())
