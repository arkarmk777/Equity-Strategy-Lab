"""Behavioral and integration checks that run without market data."""

from io import StringIO
from unittest import TestCase

import numpy as np
import pandas as pd

from equity_lab.__main__ import analyze, demo
from equity_lab.engine import Market, read_prices, simulate
from equity_lab.sensitivity import FEATURED, crossover, rankings
from equity_lab.statistics import placebo
from equity_lab.strategies import BREAKOUT


class DataTests(TestCase):
    def test_session_alignment(self):
        p = demo()

        def csv(frame):
            return StringIO(frame.to_csv(index_label="date"))

        self.assertEqual(len(read_prices(csv(p))), 2728)
        missing = p.drop(index="2025-01-02")
        substituted = p.rename(
            index={pd.Timestamp("2023-07-05"): pd.Timestamp("2023-07-04")}
        )
        for frame in [missing, substituted, p.drop(p.index[900])]:
            with self.assertRaisesRegex(ValueError, "calendar mismatch"):
                read_prices(csv(frame))
        with self.assertRaisesRegex(ValueError, "12 stocks"):
            read_prices(csv(pd.concat([p, p[["KO"]]], axis=1)))

    def test_synthetic_pipeline(self):
        market = Market(demo())
        results = analyze(market, full=False)
        rows = results["scorecard"]
        self.assertEqual(len(rows), 10)
        self.assertTrue(np.isfinite(rows.select_dtypes("number")).all().all())
        self.assertTrue(
            (rows.groupby("strategy").days.sum() == len(market.dates)).all()
        )
        self.assertEqual(len(results["rankings"]), 3)
        self.assertEqual(len(results["execution"]), 160)


class SensitivityTests(TestCase):
    def test_one_close_delay_begins_in_cash_and_does_not_wrap(self):
        targets = np.array([[0.25], [0.5], [1.0]])
        realized = np.array([[0.10], [0.20], [-0.20]])
        delayed = simulate(targets, realized, pd.RangeIndex(3), lag=1)
        np.testing.assert_allclose(delayed.gross, [0, 0.05, -0.1])
        np.testing.assert_allclose(delayed.turnover, [0, 0.25, 0.25])
        np.testing.assert_allclose(delayed.net, [0, 0.04975, -0.10025])

    def test_drift_rebalances_winners_and_losers(self):
        targets = np.full((2, 2), 0.5)
        realized = np.array([[0.1, -0.1], [0.0, 0.0]])
        pnl = simulate(targets, realized, pd.RangeIndex(2), drift=True)
        np.testing.assert_allclose(pnl.turnover, [1, 0.1])
        np.testing.assert_allclose(pnl.net, [-0.001, -0.0001])

    def test_bad_panels_fail_before_simulation(self):
        for arr in [np.ones(3), np.empty((0, 2)), np.array([[np.nan]])]:
            with self.assertRaises(ValueError):
                simulate(arr, arr, pd.RangeIndex(len(arr)))

    def test_equal_sharpe_root_and_missing_crossing(self):
        reference = pd.DataFrame({"gross": [0.02, -0.01, 0.005], "turnover": 0.0})
        active = reference.assign(gross=reference.gross + 0.002, turnover=1.0)
        self.assertAlmostEqual(crossover(active, reference), 20.0)
        self.assertTrue(np.isnan(crossover(active.assign(turnover=0.1), reference)))

    def test_placebo_ties_respect_the_same_four_slots(self):
        scores = np.ones((510, 5))
        returns = np.zeros_like(scores)
        returns[:, 0] = np.linspace(-0.01, 0.01, len(scores))
        baseline = placebo(scores, returns, draws=3)
        returns[:, -1] = 0.5
        self.assertEqual(placebo(scores, returns, draws=3), baseline)

    def test_published_baseline_and_cost_reversal(self):
        grid = pd.read_csv("results/execution.csv")
        self.assertEqual(len(grid), 160)
        subset = grid.query("lag_sessions==0 and turnover_model=='target'")
        card = pd.read_csv("results/scorecard.csv")
        keys = ["strategy", "period"]
        expected = card[card.strategy.isin(FEATURED)].set_index(keys).sort_index()
        actual = subset[subset.cost_bps == 10].set_index(keys).sort_index()
        pd.testing.assert_frame_equal(
            actual[["sharpe", "annual_cost", "cagr"]],
            expected[["sharpe", "annual_cost", "cagr"]],
        )
        sr = subset[subset.period == "research"].pivot(
            index="cost_bps", columns="strategy", values="sharpe"
        )
        self.assertGreater(sr.loc[10, BREAKOUT], sr.loc[10, "Equal weight"])
        self.assertLess(sr.loc[25, BREAKOUT], sr.loc[25, "Equal weight"])

    def test_ranks_exclude_benchmarks_and_preserve_order(self):

        card = pd.read_csv("results/scorecard.csv")
        pairs = pd.read_csv("results/rankings.csv")
        expected = rankings(card)
        pd.testing.assert_frame_equal(
            pairs, expected, check_names=False, check_dtype=False
        )
        self.assertEqual(len(pairs), 29)
        self.assertEqual(pairs.iloc[0].strategy, BREAKOUT)
        self.assertEqual(pairs.iloc[0].later_rank, 8)
        self.assertAlmostEqual(
            pairs.research_rank.corr(pairs.later_rank), 0.03202, places=5
        )
