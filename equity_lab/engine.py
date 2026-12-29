"""Close-to-close simulation with one trading day between a decision and its P&L."""

import numpy as np
import pandas as pd

from .calendar import study_dates

STOCKS = [
    "NVDA",
    "GOOGL",
    "AMZN",
    "AAPL",
    "MSFT",
    "JPM",
    "JNJ",
    "CAT",
    "XOM",
    "WMT",
    "META",
    "KO",
]
TICKERS = STOCKS + ["SPY"]
FIRST = "2017-01-03"
LAST = "2026-11-05"
WINDOWS = {
    "research": ("2017-01-04", "2024-12-31"),
    "later": ("2025-01-02", "2026-11-06"),
}
CAP = 0.25
LIMIT = 0.20
TRADING_DAYS = 252
COST_BPS = 10


def validate(prices):
    if (
        not isinstance(prices.index, pd.DatetimeIndex)
        or prices.index.hasnans
        or not prices.index.is_unique
        or not prices.index.is_monotonic_increasing
    ):
        raise ValueError("Expected unique trading dates in increasing order")
    if not prices.columns.is_unique or set(TICKERS) != set(prices.columns):
        raise ValueError("Expected 12 stocks and SPY. See the input schema.")
    prices = prices[TICKERS].astype(float)
    if not np.isfinite(prices.values).all() or (prices <= 0).any().any():
        raise ValueError("Prices must be finite and positive")
    return prices


def read_prices(path):
    prices = validate(pd.read_csv(path, index_col="date", parse_dates=["date"]))
    prices = prices.loc[: WINDOWS["later"][1]]
    expected = study_dates()
    if not prices.index.equals(expected):
        missing = expected.difference(prices.index)
        extra = prices.index.difference(expected)
        raise ValueError(
            f"Study calendar mismatch. First missing dates {missing[:3].strftime('%Y-%m-%d').tolist()}, "
            f"first unexpected dates {extra[:3].strftime('%Y-%m-%d').tolist()}"
        )
    return prices


def simulate(targets, realized, dates, cost_bps=COST_BPS, *, lag=0, drift=False):
    """Apply pre-sized decisions to next-session returns, optionally delaying fills a close."""
    targets = np.asarray(targets, dtype=float)
    realized = np.asarray(realized, dtype=float)
    if (
        targets.ndim != 2
        or not targets.size
        or not np.isfinite(targets).all()
        or not np.isfinite(realized).all()
        or lag not in (0, 1)
        or targets.shape != realized.shape
        or len(targets) != len(dates)
        or not np.isfinite(cost_bps)
        or cost_bps < 0
    ):
        raise ValueError("Invalid panel dimensions or costs")
    if lag:
        targets = np.vstack((np.zeros_like(targets[:1]), targets[:-1]))
    gross = np.sum(targets * realized, axis=1)
    previous = targets[:-1]
    if drift:
        # Carry yesterday's positions through their returns, with zero yield on cash.
        if (gross[:-1] <= -1).any():
            raise ValueError("Cannot rebalance a depleted portfolio")
        previous = previous * (1 + realized[:-1]) / (1 + gross[:-1, None])
    turnover = np.abs(targets - np.vstack((np.zeros_like(targets[:1]), previous))).sum(
        axis=1
    )
    return pd.DataFrame(
        {
            "gross": gross,
            "turnover": turnover,
            "net": gross - turnover * cost_bps / 10000,
            "invested": targets.sum(axis=1),
        },
        index=dates,
    )


class Market:
    """Cache trailing covariances once for all strategies."""

    def __init__(self, prices, first=FIRST, last=LAST):
        self.prices = validate(prices)
        dates = prices.index
        self.pos = np.flatnonzero(
            (dates >= pd.Timestamp(first)) & (dates <= pd.Timestamp(last))
        )
        if not len(self.pos) or self.pos[0] < 252 or self.pos[-1] + 1 >= len(dates):
            raise ValueError(
                "Need 252 past returns and a following close for every decision"
            )
        self.decisions = dates[self.pos]
        self.dates = dates[self.pos + 1]
        ret = self.prices.pct_change(fill_method=None).to_numpy()
        self.realized = ret[self.pos + 1]
        self.risk = np.array([np.cov(ret[i - 62 : i + 1].T) for i in self.pos])

    def size(self, raw):
        w = np.asarray(raw, dtype=float)
        if w.shape != (len(self.pos), len(TICKERS)) or not np.isfinite(w).all():
            raise ValueError("Invalid target panel")
        if (
            (w < -1e-9).any()
            or (w[:, :-1] > CAP + 1e-9).any()
            or (w.sum(axis=1) > 1 + 1e-9).any()
        ):
            raise ValueError(
                "Invalid long-only allocation, stock cap or gross exposure"
            )
        vol = np.sqrt(np.maximum(0.0, 252 * np.einsum("ni,nij,nj->n", w, self.risk, w)))
        return w * (LIMIT / np.maximum(vol, LIMIT))[:, None]

    def backtest(self, raw):
        return simulate(self.size(raw), self.realized, self.dates)
