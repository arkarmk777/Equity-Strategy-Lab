# Equity Strategy Lab

**How much can a weekly breakout strategy afford to pay for trading?** In a backtest of 12 US stocks, breakout and equal weighting reached the same Sharpe ratio at **21.2 basis points per dollar traded**. At 10 basis points, breakout led 1.41 to 1.30. At 25, equal weighting led 1.29 to 1.25.

[Run the offline demo](#run-the-project) · [Compare 29 rules](results/rankings.csv) · [Read the methods](METHODS.md) · [Inspect the tests](tests/)

![Research-period Sharpe falls faster for weekly breakout than for equal weighting as costs increase. The lines cross at 21.2 basis points.](results/costs.svg)

## Why the benchmark matters

I compared 29 rules with two benchmarks, SPY and an equal allocation to the same 12 stocks. Every portfolio uses a 20% forecast volatility ceiling. At 10 basis points per dollar traded, the research-period cost averaged **1.86% a year for breakout** versus **0.08% for equal weighting**.

Changing the benchmark from risk-scaled SPY to equal weighting reduced breakout’s [estimated annual alpha](results/regressions.csv) from 14.0% to 7.0%. The Newey–West t-statistic fell from 3.42 to 1.85. The case for active stock selection is weaker when the benchmark holds the same stocks.

| Execution assumption | Breakout Sharpe at 10 bps | Equal-weight Sharpe at 10 bps | Cost at equal Sharpe |
| --- | ---: | ---: | ---: |
| Signal close, target turnover | 1.41 | 1.30 | 21.2 bps |
| Next close, target turnover | 1.39 | 1.29 | 20.4 bps |
| Signal close, including weight drift | 1.41 | 1.29 | 22.2 bps |
| Next close, including weight drift | 1.38 | 1.27 | 21.3 bps |

These are estimates for the 2017–2024 research window. The [execution scenarios](results/execution.csv) vary costs, timing and turnover while holding the signals fixed. In the later window, breakout remained ahead at all four tested costs. [See the crossover estimates](results/crossover.csv).

## Did the rankings persist?

Across all 29 rules, the Spearman correlation between the two periods’ Sharpe rankings was **0.032**. Breakout improved its Sharpe from 1.41 to 2.03 but fell from first to eighth. The 504-session minimum-variance strategy moved from 24th to first, with a later Sharpe of 2.28.

The original principal component portfolio (PC1) fell from fourth to 23rd. I selected inverse PC1 after reviewing the later returns. That decision and the fixed stock universe limit what the comparison says about future performance.

![Annualized net Sharpe ratios for three selected strategies and two risk-scaled benchmarks](results/comparison.svg)

| Portfolio | Research CAGR | Research drawdown | Later CAGR | Later drawdown |
| --- | ---: | ---: | ---: | ---: |
| Weekly breakout + momentum | 25.83% | −22.48% | 34.22% | −11.13% |
| Original PC1 | 28.19% | −29.03% | 11.97% | −20.28% |
| Inverse PC1 | 16.25% | −21.95% | 25.28% | −16.07% |
| Equal weight | 22.30% | −23.16% | 22.10% | −19.08% |
| SPY | 12.67% | −25.66% | 10.68% | −18.64% |

Research covers 4 Jan 2017 through 31 Dec 2024 (2,011 returns). The later window covers 2 Jan 2025 through 6 Nov 2026 (464 returns). Figures use the 10 bps signal-close simulation. Drawdowns are peak-to-trough losses within each window.

[All 31 portfolios](results/scorecard.csv) · [Benchmark regressions](results/regressions.csv) · [Methods and limitations](METHODS.md)

## How much could strategy selection explain?

- **29 trials.** The [deflated Sharpe estimates](results/search.csv) were 0.962 for breakout and 0.816 for inverse PC1. These approximate scores adjust for the strategy search and the shape of returns. They do not measure the probability of future outperformance.
- **6,395 variants.** Expanding the moving-average search produced many similar portfolios. Grouping related returns at three correlation cutoffs gave [breakout estimates from 0.949 to 0.971](results/grid.csv). A conclusion based on a strict 0.95 threshold depends on how the trials are counted.
- **500 timing placebos.** The [simplified daily breakout signal](results/placebo.csv) beat most versions with independently shifted stock signals (one-sided p = 0.024). This checks the signal separately from weekly rebalancing and risk scaling.

## Run the project

From the repository root with Python 3.12, install the dependencies in a virtual environment and run the offline demo.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m equity_lab --demo
python -m unittest discover -s tests -v
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. The seeded demo generates synthetic prices for three strategies and both benchmarks. Its tables go to `build/demo/`. Use a fresh directory such as `--out build/second-run` to repeat a run.

### Reproduce the study

The repository includes aggregate historical results. Exact replication requires the same adjusted price history, which is excluded from this public release. See the [input schema](METHODS.md#price-data) to use a local CSV.

```bash
python -m equity_lab --prices data/prices.csv --grid --out build/study
```

Omit `--grid` to skip the larger search. To rebuild both figures directly from the published tables, run `python -m equity_lab.chart`. No price file is needed for the figures or tests.

## Code guide

| Module | Responsibility |
| --- | --- |
| [engine.py](equity_lab/engine.py) | Validate prices, size positions and calculate next-session returns |
| [strategies.py](equity_lab/strategies.py) | Build PCA, momentum, breakout, risk parity, minimum variance and trend portfolios |
| [statistics.py](equity_lab/statistics.py) | Compute performance, benchmark regressions, multiple-testing adjustments and placebos |
| [sensitivity.py](equity_lab/sensitivity.py) | Test costs, delayed fills and weight drift, solve for equal Sharpe and rank strategies |
| [grid.py](equity_lab/grid.py) | Expand the moving-average search and group correlated variants |
| [tests](tests/) | Check execution timing, risk limits, costs, data quality and statistics |
