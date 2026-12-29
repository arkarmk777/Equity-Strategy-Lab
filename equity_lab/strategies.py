"""Allocation, trend, reversion and ranked portfolios, adapted from the research notebook."""

import numpy as np
from scipy.optimize import minimize

from .engine import CAP, STOCKS

BREAKOUT = "Breakout + momentum, weekly"
INVERSE = "Inverse PC1 exposure, 252d"
ORIGINAL = "PC1 long-only, 252d"
BENCHMARKS = ("SPY", "Equal weight")
MA_RULES = {
    "Dual MA 75/189 (both)": (75, 189),
    "Dual MA 50/200 (both), dropped": (50, 200),
    "Dual MA 75 (faithful), dropped": (75, None),
    "Dual MA 19/238 (faithful), dropped": (19, None),
}


def capped(raw):
    """Allocate proportionally among positive names. Leave infeasible excess in cash."""
    remaining = np.maximum(raw, 0.0).astype(float)
    weights = np.zeros_like(remaining)
    for _ in range(len(weights)):
        if remaining.sum() <= 0:
            break
        trial = remaining / remaining.sum() * (1 - weights.sum())
        fixed = trial > CAP
        if not fixed.any():
            return weights + trial
        weights[fixed] = CAP
        remaining[fixed] = 0.0
    return weights


def minimum_variance(cov):
    n = len(cov)
    fit = minimize(
        lambda w: w @ cov @ w,
        np.full(n, 1 / n),
        jac=lambda w: 2 * cov @ w,
        method="SLSQP",
        bounds=[(0.0, CAP)] * n,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
        options={"ftol": 1e-15, "maxiter": 1000},
    )
    if not fit.success:
        raise ValueError(f"Minimum variance solver failed: {fit.message}")
    return fit.x


def denoise(corr, n):
    values, vectors = np.linalg.eigh(corr)
    noise = values < (1 + np.sqrt(len(values) / n)) ** 2
    if noise.any():
        values[noise] = values[noise].mean()
    matrix = (vectors * values) @ vectors.T
    scales = np.sqrt(np.diag(matrix))
    return matrix / np.outer(scales, scales)


def parity(cov):
    w = 1 / np.sqrt(np.diag(cov))
    w /= w.sum()
    for _ in range(1000):
        before = w.copy()
        for i in range(len(w)):
            variance = cov[i, i]
            cross = cov[i] @ w - variance * w[i]
            budget = np.sqrt(w @ cov @ w) / len(w)
            w[i] = (np.sqrt(cross**2 + 4 * variance * budget) - cross) / (2 * variance)
        if np.max(abs(before - w)) <= 1e-12:
            return capped(w)
    raise ValueError("Risk parity did not converge")


def pc1(cov):
    vector = np.linalg.eigh(cov)[1][:, -1]
    return -vector if vector.sum() < 0 else vector


def allocations(market, full):
    returns = market.prices[STOCKS].pct_change(fill_method=None).to_numpy()
    rows = []
    residuals = []
    for i in market.pos:
        x = returns[i - 251 : i + 1]
        cov = np.cov(x.T)
        axis = pc1(cov)
        row = {ORIGINAL: capped(axis), INVERSE: capped(1 / (np.abs(axis) + 0.02))}
        if full:
            longer = returns[max(1, i - 503) : i + 1]
            sd = x.std(axis=0, ddof=1)
            if (sd <= 0).any():
                raise ValueError("Constant price in a signal window")
            corr = cov / np.outer(sd, sd)
            factor = (1 + x @ (axis / axis.sum())).cumprod()
            row["PC1 on correlation matrix, dropped"] = capped(pc1(corr) / sd)
            row["PC1 + trend switch, dropped"] = capped(axis) * float(
                factor[-50:].mean() > factor[-200:].mean()
            )
            row["Inverse PCA (inverse covariance), dropped"] = capped(
                np.linalg.solve(cov, np.ones(len(axis)))
            )
            row["Min variance RMT, 252d"] = minimum_variance(
                denoise(corr, len(x)) * np.outer(sd, sd)
            )
            for days, matrix in [(252, cov), (504, np.cov(longer.T))]:
                row[f"Min variance sample, {days}d"] = minimum_variance(matrix)
                row[f"Risk parity, {days}d"] = parity(matrix)
            centered = x - x.mean(axis=0)
            resid = centered - np.outer(centered @ axis, axis)
            residuals.append(resid[-63:].sum(axis=0) / resid.std(axis=0, ddof=1))
        rows.append(row)
    return {key: np.stack([row[key] for row in rows]) for key in rows[0]}, np.array(
        residuals
    )


def breakout_scores(closes):
    line = closes.ewm(span=12).mean() - closes.ewm(span=26).mean()
    positive = line > line.ewm(span=9).mean()
    channel = closes.rolling(20)
    entered = positive & (closes > channel.mean() + 2 * channel.std())
    active = (
        entered.astype(float).where(entered | (line < 0)).ffill().fillna(0).astype(bool)
    )
    return closes.pct_change(63, fill_method=None).where(active)


def top(scores, k=4):
    """Stable tie break by input column. Missing scores cannot win a slot."""
    order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    weights = np.zeros_like(scores, dtype=float)
    np.put_along_axis(weights, order, min(CAP, 1 / k), axis=1)
    weights[~np.isfinite(scores)] = 0
    return weights


def strategies(market, full=True):
    closes = market.prices[STOCKS]
    pos = market.pos
    count = len(pos)

    def pad(weights, spy=0.0):
        return np.column_stack([weights, np.broadcast_to(spy, count)])

    zeros = np.zeros((count, len(STOCKS)))
    yield "SPY", pad(zeros, 1.0)
    yield "Equal weight", pad(zeros + 1 / len(STOCKS))
    scores = breakout_scores(closes)
    picks = pos - pos % 5
    weekly = top(scores.to_numpy()[picks])
    yield BREAKOUT, pad(weekly, weekly.sum(axis=1) == 0)
    books, residual = allocations(market, full)
    for name, w in books.items():
        yield name, pad(w)
    if not full:
        return
    yield "Breakout, SPY fills empty slots", pad(weekly, 1 - weekly.sum(axis=1))
    vol = closes.pct_change(fill_method=None).rolling(63).std()
    adjusted = top((scores / vol).to_numpy()[picks])
    yield "Breakout, risk-adjusted ranking", pad(adjusted, adjusted.sum(axis=1) == 0)
    # The calendar can start between pick dates. Use the earlier snapshot only.
    if picks[0] < pos[0]:
        p = picks[0]
        x = closes.pct_change(fill_method=None).to_numpy()[max(1, p - 251) : p + 1]
        axis = pc1(np.cov(x.T))
        z = x - x.mean(axis=0)
        z -= np.outer(z @ axis, axis)
        first = z[-63:].sum(axis=0) / z.std(axis=0, ddof=1)
        residual = np.vstack([first, residual])
        offsets = np.searchsorted(np.r_[p, pos], picks)
    else:
        offsets = picks - pos[0]
    ranked = top(
        np.where(np.isfinite(scores.to_numpy()[picks]), residual[offsets], np.nan)
    )
    yield "Breakout, PCA residual ranking", pad(ranked, ranked.sum(axis=1) == 0)
    for days, k in [(63, 3), (63, 4), (126, 3), (126, 4), (252, 3)]:
        yield (
            f"Momentum L{days} k{k}",
            pad(top(closes.pct_change(days, fill_method=None).to_numpy()[pos], k)),
        )
    for days, band in [(22, 1.0), (22, 1.5), (10, 1.5)]:
        window = closes.rolling(days)
        z = (closes - window.mean()) / window.std()
        yield (
            f"Fade {days}d, {band} sd",
            pad(top((-z).where(z < -band).to_numpy()[pos])),
        )
    spy = market.prices.SPY
    for fast, slow in [(50, 200), (20, 100), (100, 250)]:
        trend = spy.rolling(fast).mean() > spy.rolling(slow).mean()
        yield f"Trend SPY {fast}/{slow}", pad(zeros, trend.to_numpy()[pos])
    for name, (fast, slow) in MA_RULES.items():
        active = closes > closes.rolling(fast).mean()
        if slow:
            active &= closes > closes.rolling(slow).mean()
        yield name, pad(active.to_numpy()[pos] / len(STOCKS))
