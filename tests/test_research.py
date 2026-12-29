from unittest import TestCase

import numpy as np
import pandas as pd

from equity_lab.__main__ import demo
from equity_lab.engine import Market, simulate, validate
from equity_lab.statistics import deflated, regression, scorecard
from equity_lab.strategies import capped, strategies, top


class ExecutionTests(TestCase):
    def test_initial_build_and_rotation(self):
        weights = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
        result = simulate(weights, np.zeros_like(weights), pd.RangeIndex(3))
        np.testing.assert_allclose(result.turnover, [1, 2, 0])
        np.testing.assert_allclose(result.net, [-0.001, -0.002, 0])

    def test_first_loss_counts_toward_drawdown(self):
        pnl = simulate(np.ones((2, 1)), np.array([[-0.2], [0.1]]), pd.RangeIndex(2), 0)
        self.assertAlmostEqual(scorecard(pnl)["max_drawdown"], -0.2)

    def test_future_price_changes_payoff_but_no_decision(self):
        prices = demo().iloc[:262].copy()

        def run(frame):
            m = Market(frame, frame.index[252], frame.index[-2])
            return m, {name: m.size(w) for name, w in strategies(m)}

        m1, a = run(prices)
        prices.iloc[-1, :] *= 1.10
        m2, b = run(prices)
        self.assertEqual(len(a), 31)
        for name in a:
            with self.subTest(strategy=name):
                np.testing.assert_allclose(a[name], b[name], atol=1e-12)
        self.assertEqual(m1.dates[-1], prices.index[-1])
        self.assertAlmostEqual(
            m2.realized[-1, 0], prices.iloc[-1, 0] / prices.iloc[-2, 0] - 1
        )
        self.assertFalse(np.allclose(m1.realized[-1], m2.realized[-1]))

    def test_risk_limit_never_leverages(self):
        p = demo()
        m = Market(p, p.index[252], p.index[253])
        w = np.zeros_like(m.realized)
        w[:, -1] = 1
        m.risk[:, -1, -1] = np.array([0.40, 0.10]) ** 2 / 252
        np.testing.assert_allclose(m.size(w)[:, -1], [0.5, 1])

    def test_invalid_allocations_rejected(self):
        p = demo()
        m = Market(p, p.index[252], p.index[253])
        for bad in [-0.01, 0.26, np.nan]:
            w = np.zeros_like(m.realized)
            w[:, 0] = bad
            with self.assertRaises(ValueError):
                m.size(w)

    def test_bad_prices_and_dates_rejected(self):
        p = demo().head(3)
        for frame in [
            p.iloc[::-1],
            p.iloc[[0, 0, 2]],
            p.assign(SPY=np.nan),
            p.assign(SPY=0),
            p.drop(columns="KO"),
        ]:
            with self.assertRaises(ValueError):
                validate(frame)

    def test_stock_caps_and_missing_signals(self):
        np.testing.assert_allclose(
            capped(np.array([10.0, 1.0, 0.0, -1.0])), [0.25, 0.25, 0, 0]
        )
        np.testing.assert_allclose(
            capped(np.array([10.0, 1.0, 1.0, 1.0, 1.0])), [0.25] + [0.1875] * 4
        )
        np.testing.assert_allclose(
            top(np.array([[1.0, 1.0, np.nan, 0.0]]), 1), [[0.25, 0, 0, 0]]
        )


class InferenceTests(TestCase):
    def test_recover_known_alpha_and_beta(self):
        x = pd.Series(np.arange(-20, 21) / 1000)
        r = 0.0005 + 1.2 * x + x**2 - (x**2).mean()
        fit = regression(r, x)
        self.assertAlmostEqual(fit["alpha_annual"], 0.126)
        self.assertAlmostEqual(fit["beta"], 1.2)
        self.assertTrue(np.isfinite(fit["t_nw"]))
        with self.assertRaises(ValueError):
            regression(r, x.iloc[::-1])

    def test_larger_search_with_same_dispersion_increases_penalty(self):
        pnl = pd.DataFrame(np.random.default_rng(627).normal(0.03, 1, (500, 3)))
        small = deflated(pnl, 5, 0.002)
        large = deflated(pnl, 50, 0.002)
        self.assertTrue((small.deflated_sharpe > large.deflated_sharpe).all())


class PublishedResultsTests(TestCase):
    def test_scorecard_agrees_with_search_and_growth(self):
        card = pd.read_csv("results/scorecard.csv")
        search = pd.read_csv("results/search.csv")
        self.assertEqual(len(card), 62)
        self.assertFalse(card.duplicated(["period", "strategy"]).any())
        self.assertEqual(
            set(card.strategy) - {"SPY", "Equal weight"}, set(search.strategy)
        )
        self.assertTrue((search.trials == 29).all())
        np.testing.assert_allclose(
            (1 + card.cagr) ** (card.days / 252), card.end_value / 1e6
        )
        np.testing.assert_allclose(card.avg_turnover * 0.001 * 252, card.annual_cost)
        for period, days in [("research", 2011), ("later", 464)]:
            subset = card[card.period == period]
            self.assertEqual(len(subset), 31)
            self.assertTrue((subset.days == days).all())

    def test_expanded_search_replaces_four_rules(self):
        grid = pd.read_csv("results/grid.csv")
        self.assertTrue((grid.total == 29 - 4 + grid.settings).all())
        self.assertEqual(
            grid.groupby("cutoff").clusters.first().to_dict(),
            {0.95: 23, 0.9: 15, 0.8: 7},
        )
