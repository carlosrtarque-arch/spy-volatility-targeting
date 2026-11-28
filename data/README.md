# Local market-data input

Historical market data are not included in this repository. Users must obtain a compatible dataset from a provider whose terms permit their intended access and use.

The research pipeline operates on a local CSV file without downloading market data. An optional yfinance acquisition helper is available in `src/data_loader.py`.

## Location and coverage

Create the `data/raw/` directory and place the CSV file at:

```text
data/raw/SPY_2005_2026.csv
```

The configured research period covers **3 January 2005 through 30 October 2026**, inclusive.

| Partition | Dates |
|---|---|
| Training | 1 January 2005 – 31 December 2016 |
| Validation subperiod 1 | 1 January 2017 – 31 December 2019 |
| Validation subperiod 2 | 1 January 2020 – 31 December 2020 |
| Financial test | 1 January 2021 – 30 October 2026 |

The dataset should contain actual SPY trading sessions in chronological order, without duplicate dates. Retain the full historical period for model initialization and portfolio simulation.

Do not insert artificial observations for weekends, holidays, or missing trading sessions.

## Required CSV schema

The input must be a comma-separated CSV with the following case-sensitive header:

```text
Date,Adj Close,Close,High,Low,Open,Volume
```

| Column | Description |
|---|---|
| `Date` | Trading date in YYYY-MM-DD format |
| `Adj Close` | Adjusted closing price used for daily returns and volatility estimation |
| `Close` | Unadjusted closing price |
| `High` | Unadjusted session high |
| `Low` | Unadjusted session low |
| `Open` | Unadjusted opening price |
| `Volume` | Numeric trading volume |

### Data consistency and price adjustments

Prices must be finite and positive. Missing values, duplicate dates, inconsistent adjustments, invalid volumes, and chronological ordering should be checked before running the experiments.

The next-open backtesting engine calculates adjusted opening prices using:

$$
O_t^{\mathrm{adj}} = O_t \frac{C_t^{\mathrm{adj}}}{C_t}.
$$

Adjusted and unadjusted prices must therefore follow consistent adjustment conventions.

The `validate_market_data` function in `src/data_validation.py` provides diagnostic checks for missing values, duplicate dates, chronological ordering, and non-positive required prices. It does not automatically repair the dataset.

### Optional data acquisition

The yfinance helper in `src/data_loader.py` uses `auto_adjust=False` to retain adjusted and unadjusted price fields separately.

Its end date is exclusive, so the requested date range must include the final trading session of the research period.

Always verify the downloaded data structure, coverage, and adjustment conventions. Access through a software library does not itself grant permission to redistribute the underlying market data.

## Running the experiments

From the repository root, with the dependencies installed and the dataset in place:

```bash
python -m scripts.reproduce
```

The research pipeline executes all five experiments and stores their outputs locally under `reports/`.

Exact numerical reproduction of the original study requires the same historical dataset. Newly acquired data may differ due to price adjustments, revisions, or session coverage.

The optional `--verify-reference` mode additionally requires private numerical reference files that are not publicly distributed.

## Testing without market data

The automated test suite can be executed without historical market data:

```bash
python -m pytest -q
```

All tests use synthetic inputs.

Historical datasets and generated research outputs are excluded from version control.