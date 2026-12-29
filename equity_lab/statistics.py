"""Portfolio statistics. Returns are decimal simple returns net of modeled costs."""

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

from .engine import COST_BPS, TRADING_DAYS
from .strategies import top


def scorecard(pnl):
    r = pnl.net.to_numpy()
    growth = np.cumprod(np.r_[1.0, 1 + r])
    sd = r.std(ddof=1)
    return {
        "days": len(r),
        "sharpe": np.sqrt(TRADING_DAYS) * r.mean() / sd if sd else np.nan,
        "cagr": growth[-1] ** (TRADING_DAYS / len(r)) - 1,
        "volatility": sd * np.sqrt(TRADING_DAYS),
        "max_drawdown": (growth / np.maximum.accumulate(growth) - 1).min(),
        "avg_turnover": pnl.turnover.mean(),
        "annual_cost": TRADING_DAYS * (pnl.gross - pnl.net).mean(),
        "end_value": 1_000_000 * growth[-1],
    }


def regression(r, benchmark, lags=5):
    """OLS intercept and beta with Bartlett-weighted Newey–West inference."""
    if not r.index.equals(benchmark.index) or not 0 <= lags < len(r) - 2:
        raise ValueError("Check aligned dates, length and lag count")
    design = np.column_stack([np.ones(len(r)), benchmark])
    intercept, beta = np.linalg.lstsq(design, r.to_numpy(), rcond=None)[0]
    err = r.to_numpy() - intercept - beta * benchmark.to_numpy()
    inv = np.linalg.inv(design.T @ design)
    influence = (design @ inv[:, 0]) * err
    variance = influence @ influence
    for step in range(1, lags + 1):
        variance += 2 * (1 - step / (lags + 1)) * (influence[step:] @ influence[:-step])
    se = np.sqrt((err @ err) * inv[0, 0] / (len(r) - 2))
    return {
        "alpha_annual": intercept * TRADING_DAYS,
        "beta": beta,
        "t_ols": intercept / se if se else np.nan,
        "t_nw": intercept / np.sqrt(variance) if variance > 0 else np.nan,
    }


def deflated(returns, n, variance):
    """Use trial dispersion in *daily* Sharpe units. n is the size of the search."""
    if n < 2 or variance < 0:
        raise ValueError("Need at least two trials and non-negative variance")
    gamma = np.euler_gamma
    threshold = np.sqrt(variance) * (
        (1 - gamma) * norm.isf(1 / n) + gamma * norm.isf(1 / (n * np.e))
    )
    sr = returns.mean() / returns.std()
    correction = np.sqrt(
        1 - skew(returns) * sr + (kurtosis(returns, fisher=False) - 1) * sr**2 / 4
    )
    scale = np.sqrt(len(returns) - 1) / correction
    t = sr * scale
    return pd.DataFrame(
        {
            "t": t,
            "p_bonferroni": np.minimum(1, n * norm.sf(t)),
            "deflated_sharpe": norm.cdf((sr - threshold) * scale),
        },
        index=returns.columns,
    )


def placebo(scores, next_returns, draws=500, seed=627):
    """Independently rotate each stock's score history. Daily top four, cash for empty slots."""
    rng = np.random.default_rng(seed)
    n, k = scores.shape
    if n <= 504 or scores.shape != next_returns.shape or draws < 1:
        raise ValueError(
            "Need matching panels, more than 504 days and positive draw count"
        )

    def evaluate(signal):
        weights = top(signal)
        traded = np.abs(np.diff(weights, axis=0, prepend=0.0)).sum(axis=1)
        net = (weights * next_returns).sum(axis=1) - (COST_BPS / 10000) * traded
        if net.std(ddof=1) == 0:
            raise ValueError("No variation in placebo returns")
        return np.sqrt(252) * net.mean() / net.std(ddof=1)

    actual = evaluate(scores)
    null = []
    for _ in range(draws):
        offsets = rng.integers(252, n - 252, size=k)
        shifted = np.take_along_axis(
            scores, (np.arange(n)[:, None] - offsets) % n, axis=0
        )
        null.append(evaluate(shifted))
    return {
        "draws": draws,
        "seed": seed,
        "raw_sharpe": actual,
        "null_mean": np.mean(null),
        "null_p95": np.percentile(null, 95),
        "p_value": (1 + np.count_nonzero(null >= actual)) / (1 + draws),
    }
