"""Sensibilidad original a costes del backtester de cierre.

Ejecutar: python -m scripts.run_sensitivity [--verify-reference]
Las referencias solo se leen al verificar; no intervienen en los cálculos.
"""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal

from scripts.run_backtests import build_strategy_weights
from src.backtest import backtest_with_weights
from src.bootstrap import annualized_sharpe


def evaluate_cost_scenarios(prices, strategy_weights):
    """Conserva el orden original: coste primero, después VT, BH y Fija."""
    rows = []
    for cost in [0, 0.0005, 0.001, 0.0025]:
        for name, weights in strategy_weights.items():
            simulation = backtest_with_weights(
                prices, weights, transaction_cost=cost, initial_capital=10000
            )
            # Se recorta después de simular todo el histórico, sin reiniciar posiciones.
            returns = simulation.loc[
                "2021-01-01":"2026-10-30", "Rentabilidad diaria despues de costes"
            ]
            total_return = (1 + returns).prod() - 1
            sharpe = annualized_sharpe(returns)
            rows.append({
                "Coste": cost,
                "Estrategia": name,
                "Rentabilidad": total_return,
                "Sharpe": sharpe,
            })
    return pd.DataFrame(rows)


def run_experiment(csv_path):
    """Carga precios locales y reutiliza la calibración de train ya extraída."""
    data = pd.read_csv(csv_path, index_col="Date", parse_dates=["Date"])
    prices = data["Adj Close"]
    # Solo se usan los pesos de cierre; no se ejecuta ningún motor de apertura.
    close_weights, _ = build_strategy_weights(prices)
    return evaluate_cost_scenarios(prices, close_weights)


def verify_reference(calculated, generated_path, reference_path):
    """Compara valores, orden, índices y columnas sin tolerancia numérica."""
    saved = pd.read_csv(generated_path, float_precision="round_trip")
    reference = pd.read_csv(reference_path, float_precision="round_trip")
    record = {
        "rows": len(calculated), "columns": list(calculated.columns),
        "index_names": list(calculated.index.names),
    }
    try:
        assert_frame_equal(calculated, saved, check_exact=True, check_like=False)
        assert_frame_equal(saved, reference, check_exact=True, check_like=False)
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
    (generated_path.parent / "comparison.json").write_text(
        json.dumps({generated_path.name: record}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if not record["exact_match"]:
        raise SystemExit("Discrepancia con la referencia: " + record["discrepancy"])
    print("Coincidencia exacta de valores, orden, índices y columnas en los 12 escenarios.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-reference", action="store_true",
        help="Compara la tabla con reports/reference/ sin modificarla.",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output_dir = root / "reports/generated/sensitivity"
    # Evita conservar una verificación antigua al regenerar los resultados.
    comparison_path = output_dir / "comparison.json"
    if comparison_path.exists():
        comparison_path.unlink()
    table = run_experiment(root / "data/raw/SPY_2005_2026.csv")
    output_dir.mkdir(parents=True, exist_ok=True)
    generated_path = output_dir / "cost_sensitivity_close.csv"
    table.to_csv(generated_path, index=False, float_format="%.17g", lineterminator="\n")
    print("Tabla guardada en reports/generated/sensitivity/cost_sensitivity_close.csv.")
    if args.verify_reference:
        verify_reference(table, generated_path, root / "reports/reference" / generated_path.name)


if __name__ == "__main__":
    main()
