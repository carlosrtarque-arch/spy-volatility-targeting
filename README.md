# Volatility Forecasting and Systematic Trading on SPY

A Python research project studying how volatility forecasts translate into systematic portfolio exposure. It separates forecast accuracy, investment performance, execution assumptions, and statistical uncertainty.

This initial public release contains the research code, synthetic tests, and instructions for running the experiments. Historical market data, numerical results and references, figures, and research reports are not included.

## Research design

### Volatility forecasting

The target is annualized realized volatility over the 20 trading sessions following prediction date $t$. It is assigned to $t$ for forecast evaluation, but becomes observable only after those 20 sessions have elapsed. Three estimators are compared:

- **A — Rolling historical volatility:** the sample standard deviation of the most recent 20 daily returns, annualized using 252 sessions.
- **B — Constant baseline:** the training-period mean of the historical-volatility estimates.
- **C — EWMA:** an exponentially weighted moving average of squared daily returns, with lambda 0.94 and initialization from the first 20 returns.

Forecasts are evaluated using mean absolute error (MAE) and root mean squared error (RMSE). The corrected validation script retains only observations whose complete forward window ends within its evaluation subperiod. The original evaluation remains available as a separate experiment.

### Chronological partitions

| Partition | Period | Purpose |
|---|---|---|
| Training | 2005–2016 | Baseline and fixed-exposure calibration; EWMA parameter sensitivity |
| Validation | 2017–2019 and 2020, evaluated separately | Volatility-forecast evaluation |
| Test | January 2021–30 October 2026 | Financial strategy evaluation |

The forward-label exclusion uses positions in the supplied trading calendar. Historical observations preceding an evaluation period remain available to calculate causal predictors.

### Strategies and execution

The experiments compare:

- **EWMA volatility targeting:** a 15% annualized target, with SPY exposure constrained to [0, 1].
- **Buy and hold:** full investment in SPY.
- **Fixed exposure:** a constant target weight calibrated exclusively from training-period returns.

The target weight computed after the close of session $t$ is

$$
w_t = \operatorname{clip}\!\left(\frac{0.15}{\hat{\sigma}^{\mathrm{EWMA}}_t},\,0,\,1\right).
$$

Here $\hat{\sigma}^{\mathrm{EWMA}}_t$ is the annualized EWMA volatility estimate available after that close. The execution engine determines when the target weight is applied.

Both backtesting engines retain their own execution and cost conventions:

- **Close execution:** a signal calculated at a session's closing price is traded at that close and affects the following daily return. This assumes idealized access to the final closing price.
- **Next-open execution:** a closing signal is traded at the next session's opening price. Existing positions earn the overnight return; rebalancing precedes the intraday return, during which the weight drifts with price movements.

The base transaction-cost coefficient is 0.001 per unit of turnover, initial capital is USD 10,000, and annualization uses 252 sessions. Cash returns and the risk-free rate are zero.

Backtests start in 2005 and are sliced afterward for test-period evaluation. Test capital curves are rebased to USD 10,000 while retaining inherited positions and costs; they do not represent newly funded portfolios in January 2021. Financial metrics include cumulative return, annualized volatility, annualized Sharpe ratio, and maximum drawdown.

### Statistical robustness and sensitivity

A paired moving block bootstrap resamples the three strategies' net returns jointly, preserving their within-session pairing and the ordering within each sampled block. Each execution model uses 2,000 replications, a primary block length of 20 sessions, and a generator initialized with seed 42.

The analysis examines Sharpe differences against both benchmarks, percentile intervals using the 0.025 and 0.975 quantiles, and the proportion of positive differences. Positive replication proportions are neither hypothesis-test p-values nor probabilities of future outperformance.

The implemented sensitivity analyses are:

| Analysis | Values | Scope |
|---|---|---|
| EWMA lambda | 0.80, 0.90, 0.94, 0.97, 0.99 | Training only |
| Transaction-cost coefficient | 0, 0.0005, 0.001, 0.0025 | Close-execution engine |
| Bootstrap block length | 5, 10, 20, 40, 60 sessions | Close-execution engine |

The random generator is reinitialized before each independent bootstrap experiment. Strategy signals and model parameters are not re-estimated inside bootstrap replications.

## Repository structure

```text
spy-volatility-targeting/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── README.md
├── src/                       # Financial models, backtesters, and data validation
├── scripts/                   # Experiment, reproduction, and plotting entry points
└── tests/                     # Automated tests using synthetic inputs
```

## Installation

Use CPython 3.14.10 and the direct dependency versions pinned in `requirements.txt`. The research code uses NumPy and pandas; plotting uses Matplotlib. pytest supports the test suite, and yfinance is used only by the optional acquisition helper. The requirements file is not a complete transitive dependency lock.

From the project root, on Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

On a POSIX shell, activate with `source .venv/bin/activate`. Windows is the checked platform; other platforms have not been validated.

The project itself does not require a package-install step. Run the module commands below from the repository root.

## Tests

```text
python -m pytest -q
```

The suite contains 95 automated tests using synthetic prices and signals. Historical market data, private reference files, and network access are not required.

## Run the experiments

Provide an authorized local CSV at `data/raw/SPY_2005_2026.csv`, following the [input schema and data-access instructions](data/README.md).

```text
python -m scripts.reproduce
```

This executes the five experiments in order and stops on failure. Normal execution reads the local CSV, not private reference results, and does not download prices. Outputs are created locally under `reports/generated/`, with execution logs and a manifest under `reports/generated/reproduction/`.

Each experiment can also run independently:

| Module | Purpose |
|---|---|
| `python -m scripts.evaluate_volatility` | Original forecast evaluation and training analyses |
| `python -m scripts.evaluate_volatility_purged` | Validation with complete forward windows contained within each subperiod |
| `python -m scripts.run_backtests` | Strategies under both execution models |
| `python -m scripts.run_bootstrap` | Paired bootstrap and block-length sensitivity |
| `python -m scripts.run_sensitivity` | Transaction-cost sensitivity |

After the experiments, optional local figures can be generated with:

```text
python -m scripts.generate_figures
```

Generated data, results, logs, and figures are ignored by this release's `.gitignore` and are not part of its publication set.

### Private reference verification

```text
python -m scripts.reproduce --verify-reference
```

This optional mode requires the matching historical input and private numerical reference CSVs under `reports/reference/`. No references are distributed, including cost sensitivity; hashes cannot replace those CSVs.

A newly obtained compatible dataset is not guaranteed to match the original numerical results.

## Methodological limitations

- The study concerns one asset and one historical sample; chronological partitioning does not establish that every research decision was fixed before results were inspected.
- Forward-volatility windows overlap even after boundary exclusion, leaving dependent forecast errors. Forecast accuracy and portfolio performance answer different questions.
- Both engines assume fills at specified prices. Spreads, slippage, market impact, latency, and partial execution are not explicitly modeled. Cost accounting also differs between engines.
- Exposure caps, zero cash returns, and a zero risk-free rate affect interpretation. Reduced exposure can explain risk reduction without establishing alpha.
- Bootstrap intervals are conditional on the observed strategy returns and the resampling procedure. They do not capture the entire model-selection process or future market changes.
- Cost and block-length sensitivities cover the close engine only. Test coverage supports software consistency rather than economic validity or future profitability.

## Data availability

Use market data obtained under terms that permit your intended access and use. This release provides no historical CSV, numerical reference archive, empirical results, figures, or research reports. No data-redistribution permission is implied by publishing the code. See [data/README.md](data/README.md).

## License

The project's own code, tests, and usage documentation are licensed under the [MIT License](LICENSE).

Third-party financial data, research reports, and their figures and results are not covered by this license.
