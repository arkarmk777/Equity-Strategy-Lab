"""Stress execution assumptions without refitting any portfolio."""

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .engine import COST_BPS, WINDOWS, simulate
from .statistics import scorecard
from .strategies import BENCHMARKS, BREAKOUT, INVERSE, ORIGINAL

FEATURED = (*BENCHMARKS, BREAKOUT, ORIGINAL, INVERSE)


def reprice(pnl, cost):
    return pnl.assign(net=pnl.gross - cost / 10000 * pnl.turnover)


def crossover(active, reference):
    """Find equal Sharpe on the tested cost interval. No extrapolation."""

    def gap(cost):
        return (
            scorecard(reprice(active, cost))["sharpe"]
            - scorecard(reprice(reference, cost))["sharpe"]
        )

    low, high = gap(0), gap(50)
    if not np.isfinite([low, high]).all() or low * high > 0 or low == high:
        return np.nan
    return brentq(gap, 0, 50)


def sensitivity(market, targets):
    outcomes, thresholds = [], []
    for lag in (0, 1):
        for drift in (False, True):
            runs = {
                name: simulate(
                    targets[name], market.realized, market.dates, lag=lag, drift=drift
                )
                for name in FEATURED
            }
            for period, (start, end) in WINDOWS.items():
                settings = {
                    "period": period,
                    "lag_sessions": lag,
                    "turnover_model": "drift" if drift else "target",
                }
                sample = {name: r.loc[start:end] for name, r in runs.items()}
                thresholds.append(
                    {
                        **settings,
                        "equal_sharpe_bps": crossover(
                            sample[BREAKOUT], sample["Equal weight"]
                        ),
                    }
                )
                for name, pnl in sample.items():
                    for cost in (0, COST_BPS, 25, 50):
                        stats = scorecard(reprice(pnl, cost))
                        outcomes.append(
                            {
                                **settings,
                                "strategy": name,
                                "cost_bps": cost,
                                **{
                                    k: stats[k]
                                    for k in (
                                        "sharpe",
                                        "cagr",
                                        "max_drawdown",
                                        "avg_turnover",
                                        "annual_cost",
                                    )
                                },
                            }
                        )
    return {"execution": pd.DataFrame(outcomes), "crossover": pd.DataFrame(thresholds)}


def rankings(card):
    trial = card.loc[~card.strategy.isin(BENCHMARKS)]
    sr = trial.pivot(index="strategy", columns="period", values="sharpe")
    ranks = sr.rank(ascending=False)
    return (
        sr.add_suffix("_sharpe")
        .join(ranks.add_suffix("_rank"))
        .sort_values("research_rank")
        .reset_index()
    )
