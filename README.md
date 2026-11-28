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

#### Trading strategies

Three portfolio strategies are compared:

- **EWMA volatility targeting:** dynamically adjusts exposure to SPY according to its estimated volatility, targeting an annualized portfolio volatility of 15%.
- **Buy and hold:** maintains full investment in SPY throughout the investment period.
- **Fixed exposure:** maintains a constant target allocation to SPY, calibrated exclusively using training-period returns.

For the volatility targeting strategy, the target portfolio weight at the close of session $t$ is defined as:

$$
w_t = \operatorname{clip}\left(\frac{0.15}{\hat{\sigma}_t^{\mathrm{EWMA}}},0,1\right).
$$

Here, $\hat{\sigma}_t^{\mathrm{EWMA}}$ denotes the annualized EWMA volatility estimate based on information available through session $t$.

Exposure decreases as estimated volatility increases, and vice versa. The portfolio is long-only and does not use leverage.

#### Execution models

Two backtesting engines are implemented to examine the strategy under different execution assumptions:

- **Close execution:** the signal is calculated and executed at the same closing price. The resulting portfolio exposure determines the following session's return. This is an idealized execution assumption, since the final closing price is not known in advance.
- **Next-open execution:** the signal is calculated at the close and executed at the following session's opening price. The portfolio retains its existing holdings overnight and rebalances at the open. After rebalancing, portfolio weights evolve with intraday price movements.

The next-open model serves as the primary framework for evaluating financial performance.

#### Portfolio evaluation

The main backtests assume an initial capital of USD 10,000 and proportional transaction costs of 10 basis points (0.1%) on the amount traded. Cash earns no interest, and the risk-free rate is assumed to be zero.

Portfolio simulations begin in 2005, while financial performance is evaluated exclusively over the test period, from January 2021 to October 2026.

Capital curves are normalized to USD 10,000 at the beginning of the test period, preserving the portfolio positions inherited from previous sessions and the transaction costs incurred during the test period.

Performance is assessed using cumulative return, annualized volatility, annualized Sharpe ratio, and maximum drawdown. Annualization assumes 252 trading sessions per year.

### Statistical robustness and sensitivity

#### Statistical robustness

A paired moving block bootstrap is used to assess the statistical uncertainty surrounding the differences in Sharpe ratios between volatility targeting and both benchmark strategies.

The net returns of all three strategies are resampled jointly in consecutive blocks. This preserves the contemporaneous dependence between strategies and the temporal dependence within each sampled block.

For each execution model, the main bootstrap experiment uses:

- 2,000 bootstrap replications.
- A block length of 20 trading sessions.
- A fixed random seed of 42 for reproducibility.

The analysis computes the distribution of Sharpe ratio differences, 95% percentile confidence intervals, and the proportion of replications in which volatility targeting achieves a higher Sharpe ratio than each benchmark.

The bootstrap operates on previously generated strategy returns, without re-estimating volatility forecasts, trading signals, or model parameters. 

#### Sensitivity analysis

Additional experiments examine how sensitive the analysis is to alternative modeling assumptions and parameter choices.

| Analysis | Values | Scope |
|---|---|---|
| EWMA decay parameter ($\lambda$) | 0.80, 0.90, 0.94, 0.97, 0.99 | Training period |
| Transaction costs | 0, 5, 10, 25 basis points | Close execution |
| Bootstrap block length | 5, 10, 20, 40, 60 sessions | Close execution |

The random number generator is reinitialized with the same seed before each independent bootstrap experiment to ensure reproducibility.

## Repository structure

```text
spy-volatility-targeting/
├── README.md          # Project overview and usage instructions
├── LICENSE            # MIT license
├── requirements.txt   # Python dependencies
├── .gitignore
├── data/
│   └── README.md      # Data requirements and input format
├── src/               # Financial models and backtesting engines
├── scripts/           # Research experiments and reproduction
└── tests/             # Automated tests
```

## Installation

The project was developed and tested using Python 3.14.10 on Windows. The main dependencies are NumPy, pandas, Matplotlib, pytest, and yfinance. Direct dependency versions are specified in `requirements.txt`.

Create a virtual environment and install the dependencies from the repository root.

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

**Linux and macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

Windows is the verified platform. Other operating systems have not been independently tested. Transitive dependency versions are not fully locked.

All subsequent commands should be executed from the repository root.

## Tests

Run the automated test suite with:

```bash
python -m pytest -q
```

The project includes 95 automated tests covering financial calculations, backtesting logic, execution modeling, and data validation.

The tests use synthetic inputs and do not require historical market data, private reference files, or internet access.

## Run the experiments

Historical market data are not included in this repository. To run the experiments, obtain an authorized historical SPY dataset following the [data requirements and input format](data/README.md).

Create the `data/raw/` directory and place the CSV file at:

```text
data/raw/SPY_2005_2026.csv
```

### Full research pipeline

Run all five experiments with a single command:

```bash
python -m scripts.reproduce
```

This command executes the experiments sequentially and saves the results locally in `reports/generated/`. It uses the supplied dataset without downloading additional market data.

### Individual experiments

Each experiment can also be executed independently:

| Command | Purpose |
|---|---|
| `python -m scripts.evaluate_volatility` | Volatility forecast evaluation and training analyses |
| `python -m scripts.evaluate_volatility_purged` | Forecast evaluation with forward-window boundary exclusion |
| `python -m scripts.run_backtests` | Portfolio backtesting under both execution models |
| `python -m scripts.run_bootstrap` | Statistical robustness and bootstrap block-length sensitivity |
| `python -m scripts.run_sensitivity` | Transaction-cost sensitivity |

### Generate figures

Once the experiments have been completed, generate the research figures with:

```bash
python -m scripts.generate_figures
```

Historical data, generated results, and figures are stored locally and excluded from version control.

**Reproducibility note:** The optional `--verify-reference` mode requires the original dataset and numerical reference files, which are not publicly distributed. Experiments can be run with a compatible dataset, although exact numerical agreement with the original study is not guaranteed.

## Methodological limitations

- **Generalizability:** the study focuses on a single asset and historical sample. Its conclusions may not extend to other assets or market environments.
- **Research design:** chronological data partitions reduce look-ahead bias but do not eliminate potential selection bias arising from retrospective research decisions.
- **Forecast evaluation:** overlapping forward-volatility windows introduce dependence between forecast errors. Greater forecasting accuracy does not necessarily translate into better portfolio performance.
- **Execution assumptions:** both backtesting engines assume fills at specified prices and do not explicitly model bid-ask spreads, slippage, market impact, latency, or partial fills. Transaction-cost accounting also differs between engines.
- **Portfolio assumptions:** exposure constraints, zero cash returns, and a zero risk-free rate affect performance interpretation. Risk reduction through lower exposure does not necessarily imply alpha.
- **Statistical uncertainty:** bootstrap confidence intervals are conditional on the observed strategy returns and do not account for the entire model-selection process or future changes in market conditions.
- **Sensitivity analysis:** transaction-cost and bootstrap block-length sensitivities are evaluated using the close-execution model only.

## Data availability

The source code and automated tests are publicly available. Historical market data, empirical results, figures, and the accompanying research reports are not included in this release.

To run the experiments, users must provide a compatible dataset obtained under appropriate data-access and usage permissions. See [data requirements](data/README.md) for further details.

## License

The project's own code, tests, and usage documentation are licensed under the [MIT License](LICENSE).

Third-party financial data, research reports, and their figures and results are not covered by this license.

## AI-assisted development

ChatGPT and OpenAI Codex were used throughout this project as learning and development tools. Their contributions included methodological discussions, programming assistance, code generation and review, debugging, automated testing, reproducibility checks, and documentation.

I actively participated in the research design, personally implemented substantial parts of the mathematical and financial logic, and contributed to the evaluation and interpretation of the results.

I take responsibility for the final implementation, methodological decisions, and interpretation of the research findings.