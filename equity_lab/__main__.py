"""Generate aggregate scorecards from an adjusted price panel or a synthetic demo."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .calendar import study_dates
from .engine import STOCKS, TICKERS, WINDOWS, Market, read_prices
from .sensitivity import FEATURED, rankings, sensitivity
from .statistics import deflated, placebo, regression, scorecard
from .strategies import BENCHMARKS, BREAKOUT, INVERSE, breakout_scores, strategies


def demo():
    """Study trading sessions, shared market shock and stock-specific noise."""
    rng = np.random.default_rng(627)
    index = study_dates()
    returns = rng.normal(0.00025, 0.009, (len(index), 1)) + rng.normal(
        0, 0.014, (len(index), len(TICKERS))
    )
    returns[:, -1] = returns[:, :-1].mean(axis=1)
    return pd.DataFrame(
        100 * np.exp(returns.cumsum(axis=0)), index=index, columns=TICKERS
    )


def summarize(runs):
    performance, alpha = [], []
    for period, (start, stop) in WINDOWS.items():
        for name, pnl in runs.items():
            r = pnl.loc[start:stop]
            performance.append(dict(period=period, strategy=name, **scorecard(r)))
            for benchmark in BENCHMARKS:
                if benchmark != name:
                    base = runs[benchmark].loc[start:stop, "net"]
                    alpha.append(
                        dict(
                            period=period,
                            strategy=name,
                            benchmark=benchmark,
                            **regression(r.net, base),
                        )
                    )
    return {"scorecard": pd.DataFrame(performance), "regressions": pd.DataFrame(alpha)}


def analyze(market, full=True, grid=False):
    raw_targets = dict(strategies(market, full))
    runs = {name: market.backtest(raw) for name, raw in raw_targets.items()}
    tables = summarize(runs)
    tables.update(
        sensitivity(market, {name: market.size(raw_targets[name]) for name in FEATURED})
    )
    tables["rankings"] = rankings(tables["scorecard"])
    frame = pd.DataFrame({name: r.net for name, r in runs.items()})
    trial = frame.loc[slice(*WINDOWS["research"])].drop(columns=list(BENCHMARKS))
    later = frame.loc[slice(*WINDOWS["later"])]
    tables["correlation"] = pd.DataFrame(
        [
            {
                "period": "later",
                "days": len(later),
                "correlation": later[INVERSE].corr(later[BREAKOUT]),
            }
        ]
    )
    if full:
        var = (trial.mean() / trial.std()).var()
        luck = deflated(trial, len(trial.columns), var)
        tables["search"] = (
            luck.assign(trials=len(trial.columns)).rename_axis("strategy").reset_index()
        )
        scores = (
            breakout_scores(market.prices[STOCKS])
            .loc[market.decisions[: len(trial)]]
            .to_numpy()
        )
        tables["placebo"] = pd.DataFrame(
            [placebo(scores, market.realized[: len(trial), :-1])]
        )
        if grid:
            from .grid import grid_check

            tables["grid"] = grid_check(market, trial)
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument(
        "--prices", type=Path, help="Local adjusted closes in study format"
    )
    data.add_argument(
        "--demo",
        action="store_true",
        help="Quick synthetic example with three strategies and two benchmarks",
    )
    parser.add_argument(
        "--grid",
        action="store_true",
        help="Include the larger moving-average sensitivity analysis",
    )
    parser.add_argument("--out", type=Path, help="Fresh output directory")
    args = parser.parse_args()
    if args.demo and args.grid:
        parser.error("--grid requires --prices")
    out = args.out or Path("build") / ("demo" if args.demo else "study")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error("Choose a new or empty output directory to avoid mixing runs")
    if args.demo:
        print("SYNTHETIC DEMO — these figures do not represent historical performance.")
    market = Market(demo() if args.demo else read_prices(args.prices))
    tables = analyze(market, full=not args.demo, grid=args.grid)
    out.mkdir(exist_ok=True, parents=True)
    for name, results in tables.items():
        results.to_csv(out / f"{name}.csv", index=False, float_format="%.10g")
    print(
        tables["scorecard"]
        .pivot(index="strategy", columns="period", values="sharpe")
        .round(3)
    )
    print(f"Saved {len(tables)} aggregate tables in {out}")


if __name__ == "__main__":
    main()
