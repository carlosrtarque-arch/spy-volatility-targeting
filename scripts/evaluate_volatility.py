"""Evaluación original de volatilidad, extraída de prueba.py sin cambiar el método.

Ejecutar: python -m scripts.evaluate_volatility [--verify-reference]
Las referencias se leen solo al verificar; no intervienen en los cálculos.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from src.volatility import (
    calculate_ewma_volatility,
    calculate_forward_volatility,
    calculate_rolling_volatility,
)


def calcular_errores(observado, prediccion):
    """MAE y RMSE originales para series con las mismas fechas y orden."""
    if not observado.index.equals(prediccion.index):
        raise ValueError("Las observaciones y predicciones deben tener las mismas fechas.")

    errores = prediccion - observado
    mae = errores.abs().mean()
    rmse = np.sqrt((errores ** 2).mean())
    return mae, rmse


def calculate_volatilities(prices):
    """Conserva el histórico completo, incluidos los NaN de ambos extremos."""
    return pd.DataFrame({
        "past_volatility": calculate_rolling_volatility(
            prices, window=20, trading_days=252
        ),
        "future_volatility": calculate_forward_volatility(
            prices, window=20, trading_days=252
        ),
        "ewma_volatility": calculate_ewma_volatility(
            prices, lambda_=0.94, trading_days=252
        )["Volatilidad_EWMA"],
    })


def evaluate_validation(volatility, train_mean):
    """Compara A: histórica, B: media de train, C: EWMA 0,94."""
    periods = {
        "2017-2019": volatility.loc["2017-01-01":"2019-12-31"],
        "2020": volatility.loc["2020-01-01":"2020-12-31"],
    }
    results = []
    observations = {}
    for period, validation in periods.items():
        observed = validation["future_volatility"]
        predictions = pd.DataFrame({
            "A": validation["past_volatility"],
            "B": train_mean,
            "C": validation["ewma_volatility"],
        }, index=validation.index)

        errors = {}
        for model in predictions.columns:
            mae, rmse = calcular_errores(observed, predictions[model])
            errors[f"MAE {model}"] = mae
            errors[f"RMSE {model}"] = rmse
        results.append(errors)
        observations[period] = predictions.assign(observed=observed)

    errors_table = pd.DataFrame(
        results, index=list(periods),
        columns=["MAE A", "MAE B", "MAE C", "RMSE A", "RMSE B", "RMSE C"],
    )
    paired_observations = pd.concat(observations, names=["Periodo", "Fecha"])
    return errors_table, paired_observations


def ewma_parameter_sensitivity(prices, future_volatility, lambda_values):
    """Reproduce la sensibilidad original sin elegir un nuevo parámetro."""
    lambdas, mae_values, rmse_values = [], [], []
    for lambda_ in lambda_values:
        prediction = calculate_ewma_volatility(
            prices, lambda_, trading_days=252
        )["Volatilidad_EWMA"]
        prediction = prediction.loc[future_volatility.index]
        mae, rmse = calcular_errores(future_volatility, prediction)
        lambdas.append(lambda_)
        mae_values.append(mae)
        rmse_values.append(rmse)

    result = pd.DataFrame({"MAE": mae_values, "RMSE": rmse_values}, index=lambdas)
    result.index.name = "Lambda"
    return result


def run_experiment(csv_path):
    """Calcula el experimento usando únicamente los precios locales y src."""
    data = pd.read_csv(csv_path, index_col="Date", parse_dates=["Date"])
    prices = data["Adj Close"]
    history = calculate_volatilities(prices)
    volatility = history.dropna()

    train = volatility.loc["2005-01-01":"2016-12-31"]
    train_selection = train.iloc[:-20]
    # B usa toda la volatilidad pasada de train, igual que en prueba.py.
    train_mean = train["past_volatility"].mean()
    # Se preservan las etiquetas de validation que cruzan al siguiente periodo.
    errors, observations = evaluate_validation(volatility, train_mean)

    sensitivity = ewma_parameter_sensitivity(
        prices.loc[:"2016-12-31"],
        train_selection["future_volatility"],
        [0.80, 0.90, 0.94, 0.97, 0.99],
    )
    correlation = train_selection[["past_volatility", "future_volatility"]].corr()
    return {
        "validation_errors": errors,
        "ewma_train_sensitivity": sensitivity,
        "train_correlation": correlation,
        "validation_observations": observations,
        "volatility_history": history,
    }


def read_result(path, name):
    """Lee los float64 sin perder precisión; restaura índices de fecha."""
    options = {"index_col": 0, "float_precision": "round_trip"}
    if name == "volatility_history":
        options["parse_dates"] = [0]
    elif name == "validation_observations":
        options.update(index_col=[0, 1], parse_dates=["Fecha"])
    return pd.read_csv(path, **options)


def verify_reference(tables, output_dir, reference_dir):
    """Compara cálculo, CSV generado y referencia sin tolerancia numérica."""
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
        record["generated_sha256"] = hashlib.sha256(generated_path.read_bytes()).hexdigest()
        record["reference_sha256"] = hashlib.sha256(reference_path.read_bytes()).hexdigest()
        record["identical_csv_bytes"] = generated_path.read_bytes() == reference_path.read_bytes()
        comparison[f"{name}.csv"] = record

    (output_dir / "comparison.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    failed = [name for name, record in comparison.items() if not record["exact_match"]]
    if failed:
        raise SystemExit("Discrepancias con la referencia: " + ", ".join(failed))
    print("Coincidencia exacta de valores, índices y columnas en las cinco tablas.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-reference", action="store_true",
        help="Compara directamente las cinco tablas con reports/reference/ sin modificarla.",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    tables = run_experiment(root / "data/raw/SPY_2005_2026.csv")
    output_dir = root / "reports/generated/volatility"
    output_dir.mkdir(parents=True, exist_ok=True)
    # Evita dejar una comparación antigua si se regeneran las tablas sin verificar.
    comparison_path = output_dir / "comparison.json"
    if comparison_path.exists():
        comparison_path.unlink()
    for name, table in tables.items():
        table.to_csv(
            output_dir / f"{name}.csv", float_format="%.17g", lineterminator="\n"
        )
    print("Tablas guardadas en reports/generated/volatility/.")
    if args.verify_reference:
        verify_reference(tables, output_dir, root / "reports/reference")


if __name__ == "__main__":
    main()
