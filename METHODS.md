# Research design

## Price data

This Python implementation revisits a QF627 computational finance study. The study used a fixed adjusted-close panel through 29 October 2026, extended with returns sourced through yfinance. The run here uses 2,728 trading dates from 4 January 2016 through 6 November 2026. Later rows are ignored. Exact adjusted histories can differ by vendor and revision date.

Supply a CSV with one row per US trading day, ISO dates and the following header.

```csv
date,NVDA,GOOGL,AMZN,AAPL,MSFT,JPM,JNJ,CAT,XOM,WMT,META,KO,SPY
```

Prices must be positive and finite. The loader checks the full [study calendar](equity_lab/calendar.py) and rejects duplicate, missing or unexpected sessions within the window. A single missing date would shift every subsequent five-session rebalance. The seeded demo uses the same calendar and replaces every price with a synthetic path. All returns are simple percentage changes. The first year provides estimation history.

## Portfolio construction

- **Weekly breakout.** Enter when the 12/26 exponential moving average difference (MACD) exceeds its nine-period signal and price clears its 20-day mean by two standard deviations. Exit when MACD is negative. Every fifth trading row, starting at row zero, rank eligible stocks by 63-session return. Assign 25% per pick up to four names. Hold unused slots in cash. Switch to SPY if there are no picks.
- **Original PC1.** Estimate the leading eigenvector of the trailing 252-session stock return covariance matrix. Orient its sign so the loadings sum to a nonnegative value, drop negative loadings and allocate proportionally subject to the cap.
- **Inverse PC1.** Start with weights proportional to the reciprocal of each absolute loading plus 0.02 in the denominator. A revised selection rule required research beta to SPY of at most one. The change was made on 17 November 2026, after reviewing later outcomes. In the later period the [daily net return correlation](results/correlation.csv) between breakout and inverse PC1 was 0.449.
- **Alternatives.** The search also includes mean reversion, trend filters, momentum horizons, alternative breakout rankings, risk parity and minimum variance. The 504-day estimators use expanding history until enough data are available. Labels marked “dropped” retain discarded experiments in the trial count. Two historical labels include “faithful” to identify the original single-window implementation. The 19/238 variant uses only its 19-day average, and the 75 variant uses only its 75-day average.

## Execution model

1. At close *t*, compute targets using information through that close. Limit each stock to 25% with long-only exposure of at most 100%. SPY is exempt from the single-stock cap.
2. Estimate annualized portfolio volatility using the trailing 63 daily returns. Scale exposure down proportionally above 20%. This daily check also applies to weekly portfolios. Realized volatility can exceed the estimate.
3. Apply the targets to the close-to-close return from *t* to *t + 1*. Charge 10 basis points per unit of absolute change in target weights, including initial investment from cash. A complete switch between two assets costs 20 basis points. Carry positions across the period boundary.
4. Use 252 trading days per year and zero interest on cash. Sharpe is annualized mean net return divided by annualized sample volatility. CAGR compounds daily net returns. Drawdown includes the initial wealth peak. Each reporting period starts with a normalized $1 million for the end-value calculation.

The base case assumes fills at the signal close. The annual cost column is 252 times the mean daily cost. The calculations ignore market impact, bid-ask dynamics, taxes and funding costs.

## Cost and execution sensitivity

The [execution table](results/execution.csv) covers five portfolios, two time windows, two execution times, two turnover definitions and four cost levels (0, 10, 25 and 50 bps). Each row uses the original signals and risk estimates.

- With a one-session delay, targets calculated at close *t* first earn the return from *t + 1* to *t + 2*. The simulation starts in cash. The shift happens before splitting the evaluation periods so that positions carry over.
- The target model measures the absolute change between successive desired weights. The drift model first updates the previous holdings for market moves, dividing each position’s grown value by gross portfolio wealth. It then trades back to the new targets. Costs are deducted from daily returns and excluded from the drift calculation.
- To estimate the [equal-Sharpe cost](results/crossover.csv), reprice both daily series at a common cost and solve for a zero difference in annualized Sharpe with Brent’s method. Leave the estimate blank when the endpoints do not bracket a crossing between 0 and 50 bps. The chart connects four observed scenarios. Its dashed marker comes from the numerical solution.

## Ranking stability

Rank strategies by net Sharpe within each period, using average ranks for ties and excluding both benchmarks. Compute the Pearson correlation of those ranks to obtain Spearman’s coefficient. The [29 paired ranks](results/rankings.csv) describe this sample. Many rules share exposures and some were devised after seeing later results, so these are dependent comparisons.

## Statistical checks

Daily net returns are regressed separately on each benchmark plus an intercept. Annual alpha is 252 times the daily intercept. The tables report OLS and Newey–West t-statistics for that intercept, using five lags and Bartlett weights for the latter.

The research-period search uses daily Sharpe dispersion across the 29 trials to estimate a selection threshold. The deflated Sharpe statistic adjusts for skewness and kurtosis. The table also includes one-sided Bonferroni-adjusted p-values. These diagnostics cannot remove bias from prior inspection of the data.

The expanded search replaces four moving-average rules with 70 single-window and 6,300 dual-window rules. It checks those four implementations against the main engine. Average-linkage clustering uses one minus pairwise return correlation. At cutoffs of 0.95, 0.90 and 0.80, the 6,395 strategies form 23, 15 and 7 groups. Each sensitivity calculation uses the group count and the variance of the group mean daily Sharpes. Clustering is an approximation to the number of independent trials.

For the placebo test, rotate each stock’s score history independently by at least 252 sessions in either circular direction. Rank daily, leave empty positions in cash and charge the same turnover rate. This variant omits the SPY fallback and volatility scaling. Independent shifts also disrupt co-movement between stocks, so the test cannot isolate timing alone. Ties are broken in ticker-column order to maintain the four-position limit. With seed 627, 11 of 500 rotations matched or exceeded the observed Sharpe. The plus-one p-value is 12/501.

## Limits on interpretation

The fixed universe was known at the end of the study, creating survivorship and selection risk. Some later-period results were visible during strategy development. The short second window and the revised PCA rule make this a retrospective comparison. A stronger follow-up would freeze the rules, use a point-in-time universe and evaluate unseen returns with independently calibrated costs and delayed execution.
