"""Reproduce los backtests principales con los motores existentes de src.

Ejecutar: python -m scripts.run_backtests [--verify-reference]
Las referencias solo se leen al verificar; no intervienen en los cálculos.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from src.backtest import backtest_with_weights
from src.backtest_open import backtest_next_open
from src.strategies import strategy_performance_metrics, volatility_targeting
from src.volatility import calculate_ewma_volatility


def build_strategy_weights(prices, target_vol=0.15, lambda_=0.94):
    """Conserva las calibraciones de cierre y apertura."""
    ewma = calculate_ewma_volatility(
        prices, lambda_=lambda_, trading_days=252
    )["Volatilidad_EWMA"]

    vt_weights = volatility_targeting(ewma, target_vol=target_vol)

    train_returns = prices.pct_change().loc["2005-01-01":"2016-12-31"]
    train_volatility = train_returns.std() * np.sqrt(252)

    fixed_close = volatility_targeting(train_volatility, target_vol=target_vol)
    fixed_open = min(1.0, target_vol / train_volatility)
    close_weights = {
        "VT": vt_weights,
        "BH": pd.Series(1, index=prices.index),
        "Fija": pd.Series(fixed_close, index=prices.index),
    }
    open_weights = {
        "VT": vt_weights,
        "BH": pd.Series(1.0, index=prices.index),
        "Fija": pd.Series(fixed_open, index=prices.index),
    }
    return close_weights, open_weights


def select_test_returns(results, return_column):
    """Recorta después de simular, conservando las posiciones heredadas."""
    return pd.DataFrame({
        name: result[return_column].loc["2021-01-01":"2026-10-30"]
        for name, result in results.items()
    }).dropna()


def calculate_global_metrics(returns, capital, initial_capital):
    """Delega las métricas financieras en la implementación original."""
    return {
        name: strategy_performance_metrics(
            returns[name], capital[name], initial_capital=initial_capital
        )
        for name in returns.columns
    }


def calculate_annual_metrics(close_results, initial_capital):
    """Reproduce la tabla anual original; 2026 termina con el CSV en octubre."""
    strategies = {
        "VT": close_results["VT"],
        "BH": close_results["BH"],
        "fija": close_results["Fija"],
    }
    rows = []
    for year in range(2021, 2027):
        row = {"Año": year}
        for name, result in strategies.items():
            returns = result.loc[str(year), "Rentabilidad diaria despues de costes"]
            # Se reconstruye el capital cada año, sin reiniciar el backtester.
            capital = initial_capital * (1 + returns).cumprod()
            total_return, volatility, sharpe, drawdown = strategy_performance_metrics(
                returns, capital, initial_capital
            )
            row[f"Rentabilidad {name}"] = total_return
            row[f"Sharpe {name}"] = sharpe
            row[f"Volatilidad {name}"] = volatility
            row[f"MDD {name}"] = drawdown
        rows.append(row)
    return pd.DataFrame(rows).set_index("Año")


def calculate_annual_exposure(vt_result):
    """Exposición aplicada media y turnover acumulado originales de VT al cierre."""
    test = vt_result.loc["2021-01-01":"2026-10-30"]
    table = pd.DataFrame({
        "Exposición media": test["Exposicion aplicada al retorno diario"].groupby(
            test.index.year
        ).mean(),
        "Turnover acumulado": test["Volumen relativo negociado"].groupby(
            test.index.year
        ).sum(),
    })
    table.index.name = "Año"
    return table


def run_experiment(
    csv_path,
    target_vol=0.15,
    lambda_=0.94,
    transaction_cost=0.001,
    initial_capital=10000
):
    """Ejecuta seis backtests sobre todo el histórico."""
    data = pd.read_csv(csv_path, index_col="Date", parse_dates=["Date"])
    prices = data["Adj Close"]

    close_weights, open_weights = build_strategy_weights(
        prices, target_vol=target_vol, lambda_=lambda_
    )
    close_results = {
        name: backtest_with_weights(
            prices, weights, transaction_cost=transaction_cost,
            initial_capital=initial_capital,
        )
        for name, weights in close_weights.items()
    }
    open_results = {
        name: backtest_next_open(
            data, weights, transaction_cost=transaction_cost,
            initial_capital=initial_capital,
        )
        for name, weights in open_weights.items()
    }

    close_returns = select_test_returns(
        close_results, "Rentabilidad diaria despues de costes"
    )
    open_returns = select_test_returns(open_results, "Retorno neto")
    # Mismas reconstrucciones que la línea base, sin compra inicial adicional.
    close_capital = pd.DataFrame({
        name: initial_capital * (1 + close_returns[name]).cumprod()
        for name in close_returns.columns
    })
    open_capital = initial_capital * (1 + open_returns).cumprod()
    close_metrics = calculate_global_metrics(close_returns, close_capital, initial_capital)
    open_metrics = calculate_global_metrics(open_returns, open_capital, initial_capital)
    metric_names = [
        "Rentabilidad acumulada", "Volatilidad anualizada",
        "Sharpe anualizado", "Maximum drawdown",
    ]
    global_close = pd.DataFrame({
        "Buy and hold": close_metrics["BH"],
        "Exposicion fija": close_metrics["Fija"],
        "Volatility targeting": close_metrics["VT"],
    }, index=metric_names)
    global_close.index.name = "Métrica"
    global_open = pd.DataFrame(open_metrics, index=metric_names)
    execution_comparison = pd.DataFrame({
        "Ejecución al cierre": close_metrics["VT"],
        "Ejecución siguiente apertura": open_metrics["VT"],
    }, index=metric_names)

    return {
        "global_metrics_close": global_close,
        "global_metrics_open": global_open,
        "execution_comparison_vt": execution_comparison,
        "annual_metrics_close": calculate_annual_metrics(close_results, initial_capital),
        "annual_exposure_turnover_close_vt": calculate_annual_exposure(close_results["VT"]),
        "paired_test_returns_close": close_returns,
        "paired_test_returns_open": open_returns,
        "test_capital_close": close_capital,
        "test_capital_open": open_capital,
    }


def read_result(path, name):
    """Restaura la precisión float64 y el esquema de los índices de cada CSV."""
    options = {"index_col": 0, "float_precision": "round_trip"}
    if name.startswith(("paired_test_returns_", "test_capital_")):
        options["parse_dates"] = [0]
    elif name == "annual_exposure_turnover_close_vt":
        # CSV no almacena el dtype de DatetimeIndex.year; se restaura al leer.
        options["dtype"] = {"Año": pd.DatetimeIndex([]).year.dtype}
    return pd.read_csv(path, **options)


def verify_reference(tables, output_dir, reference_dir):
    """Compara cálculo, CSV generado y referencia con igualdad exacta."""
    comparison = {}
    for name, calculated in tables.items():
        generated_path = output_dir / f"{name}.csv"
        reference_path = reference_dir / f"{name}.csv"
        saved = read_result(generated_path, name)
        reference = read_result(reference_path, name)
        record = {"rows": len(calculated), "columns": list(calculated.columns)}
        try:
            assert_frame_equal(calculated, saved, check_exact=True)
            assert_frame_equal(saved, reference, check_exact=True)
        except AssertionError as error:
            record.update(exact_match=False, discrepancy=str(error))
        else:
            record.update(exact_match=True, max_absolute_difference=0.0)
        generated_bytes = generated_path.read_bytes()
        reference_bytes = reference_path.read_bytes()
        record.update(
            generated_sha256=hashlib.sha256(generated_bytes).hexdigest(),
            reference_sha256=hashlib.sha256(reference_bytes).hexdigest(),
            identical_csv_bytes=generated_bytes == reference_bytes,
        )
        comparison[f"{name}.csv"] = record

    (output_dir / "comparison.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    failed = [name for name, record in comparison.items() if not record["exact_match"]]
    if failed:
        raise SystemExit("Discrepancias con la referencia: " + ", ".join(failed))
    print("Coincidencia exacta de valores, fechas, índices y columnas en las nueve tablas.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-reference", action="store_true",
        help="Compara las nueve tablas con reports/reference/ sin modificarla.",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    tables = run_experiment(root / "data/raw/SPY_2005_2026.csv")
    output_dir = root / "reports/generated/backtests"
    output_dir.mkdir(parents=True, exist_ok=True)
    comparison_path = output_dir / "comparison.json"
    if comparison_path.exists():
        comparison_path.unlink()
    for name, table in tables.items():
        table.to_csv(
            output_dir / f"{name}.csv", float_format="%.17g", lineterminator="\n"
        )
    print("Tablas guardadas en reports/generated/backtests/.")
    if args.verify_reference:
        verify_reference(tables, output_dir, root / "reports/reference")


if __name__ == "__main__":
    main()
