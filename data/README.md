# Local market-data input

This release distributes no historical prices, numerical results, reference files, or research reports. Obtain a local input from a provider or archive whose conditions permit your intended access and use.

The experiment runner does not download market data. `src/data_loader.py` provides an optional yfinance acquisition helper, which is separate from the offline workflow. Availability through an API or an open-source client does not itself establish redistribution permission.

## Location and coverage

Place the CSV at:

```text
data/raw/SPY_2005_2026.csv
```

Create `data/raw/` if necessary. The configured research period runs from **3 January 2005 through 30 October 2026**, inclusive. Use the asset's actual trading-session observations, in ascending date order, without duplicate dates.

| Partition | Dates |
|---|---|
| Training | 1 January 2005–31 December 2016 |
| Validation subperiod 1 | 1 January 2017–31 December 2019 |
| Validation subperiod 2 | 1 January–31 December 2020 |
| Financial test | 1 January 2021–30 October 2026 |

Partition boundaries select available sessions; they do not require non-trading days to appear in the file. Keep the full history available for initialization and inherited positions. Do not forward-fill missing sessions or manufacture calendar rows to match another dataset.

## Required CSV schema

Use a comma-separated CSV with this case-sensitive header:

```text
Date,Adj Close,Close,High,Low,Open,Volume
```

| Column | Meaning |
|---|---|
| `Date` | Trading date in YYYY-MM-DD format; parsed as the index |
| `Adj Close` | Adjusted closing price used for daily returns and volatility |
| `Close` | Unadjusted closing price |
| `High`, `Low`, `Open` | Unadjusted session prices consistent with `Close` |
| `Volume` | Numeric trading volume |

Prices must be finite and positive. Investigate missing values, duplicate dates, ordering problems, inconsistent adjustments, and invalid volumes before using the file. Preserve the provider's adjustment conventions and document the input's provenance and acquisition date.

The next-open engine forms adjusted opening prices using the same-session factor `Adj Close / Close`. Supplying inconsistently adjusted columns changes the experiment.

The existing `validate_market_data` function in `src/data_validation.py` reports missing values, duplicate dates, chronological ordering, and non-positive required prices. It diagnoses these properties without repairing the data or establishing its provenance.

If using the optional yfinance helper, its request keeps adjusted and unadjusted fields separate with `auto_adjust=False`. Its end date is exclusive; choose a permitted request that includes the final configured session. Check the returned schema, dates, and values rather than assuming a download is identical to another archive.

## Reproduction and verification

From the project root, with dependencies installed and the local input present:

```text
python -m scripts.reproduce
```

Normal execution calculates the experiments from the supplied file. No private reference archive is needed. Local numerical outputs and execution records are written under `reports/` and remain ignored.

The optional `--verify-reference` mode additionally requires matching private reference CSVs under `reports/reference/`. None of those files is distributed, including the cost-sensitivity reference. Hashes do not replace numerical references in the verifier.

A newly acquired compatible CSV may differ in adjusted prices, revisions, session coverage, or other values. It is not guaranteed to reproduce the original results. Such differences must not be concealed by tuning model parameters or changing financial conventions.

Tests use synthetic data and require neither this CSV nor reference files:

```text
python -m pytest -q
```

Keep local inputs and generated outputs outside the publication set. This release does not establish permission to redistribute market data or derived artifacts.
