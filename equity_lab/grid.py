"""Optional 6,370-rule moving-average search and dependence sensitivity."""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

from .engine import COST_BPS, LIMIT, STOCKS, TRADING_DAYS
from .statistics import deflated
from .strategies import BREAKOUT, INVERSE, MA_RULES, ORIGINAL


def grid_check(market, trial):
    n = len(trial)
    closes = market.prices[STOCKS]
    pos = market.pos[:n]
    above = {
        w: (closes > closes.rolling(w).mean()).to_numpy()[pos]
        for w in [*range(10, 80), *range(180, 270)]
    }

    def run(fast, slow):
        selected = above[fast] & above[slow] if slow else above[fast]
        raw = selected / len(STOCKS)
        vol = np.sqrt(
            TRADING_DAYS
            * np.einsum("ti,tij,tj->t", raw, market.risk[:n, :-1, :-1], raw)
        )
        targets = raw * (LIMIT / np.maximum(vol, LIMIT))[:, None]
        turnover = np.abs(np.diff(targets, axis=0, prepend=0.0)).sum(axis=1)
        return (targets * market.realized[:n, :-1]).sum(axis=1) - (
            COST_BPS / 10000
        ) * turnover

    for key, pair in MA_RULES.items():
        np.testing.assert_allclose(run(*pair), trial[key], atol=1e-12, rtol=0.0)
    settings = [(f, s) for f in range(10, 80) for s in range(180, 270)] + [
        (f, None) for f in range(10, 80)
    ]
    base = trial.drop(columns=list(MA_RULES)).to_numpy().T
    trials = np.vstack([base, np.stack([run(*pair) for pair in settings])])
    sharpes = trials.mean(axis=1) / trials.std(axis=1, ddof=1)
    tree = linkage(pdist(trials, metric="correlation"), method="average")
    rows = []
    for cutoff in [0.95, 0.90, 0.80]:
        labels = fcluster(tree, t=1 - cutoff, criterion="distance")
        grouped = pd.Series(sharpes).groupby(labels).mean()
        estimates = deflated(
            trial[[BREAKOUT, INVERSE, ORIGINAL]], len(grouped), grouped.var()
        )
        for name, r in estimates.iterrows():
            rows.append(
                {
                    "strategy": name,
                    "cutoff": cutoff,
                    "settings": len(settings),
                    "total": len(labels),
                    "clusters": len(grouped),
                    "grid_clusters": len(np.unique(labels[len(base) :])),
                    "deflated_sharpe": r.deflated_sharpe,
                }
            )
    return pd.DataFrame(rows)
