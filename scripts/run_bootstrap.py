"""Moving block bootstrap original, con retornos del backtesting reorganizado.

Ejecutar: python -m scripts.run_bootstrap [--verify-reference]
Las referencias solo se leen al verificar; no intervienen en los experimentos.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from scripts.run_backtests import run_experiment as run_backtest_experiment
from src.bootstrap import annualized_sharpe, moving_block_bootstrap


def bootstrap_sharpe_differences(returns, block_size, n_simulations=2000):
    """Reinicia la semilla al empezar cada experimento, igual que el original."""
    rng = np.random.default_rng(42)
    differences_bh = []
    differences_fixed = []
    for _ in range(n_simulations):
        # Una muestra conjunta por réplica: VT/BH/Fija comparten las mismas filas.
        sample = moving_block_bootstrap(returns, block_size=block_size, rng=rng)
        sharpe = annualized_sharpe(sample, trading_days=252)
        differences_bh.append(sharpe["VT"] - sharpe["BH"])
        differences_fixed.append(sharpe["VT"] - sharpe["Fija"])
    return pd.DataFrame({
        "VT_minus_BH": differences_bh,
        "VT_minus_Fija": differences_fixed,
    })


def summarize_differences(draws):
    """Media, IC percentil original del 95 % y proporción positiva (no valor p)."""
    rows = []
    for benchmark, column in [("BH", "VT_minus_BH"), ("Fija", "VT_minus_Fija")]:
        # NumPy sobre los valores conserva las reducciones de las listas originales.
        differences = draws[column].to_numpy()
        interval = np.quantile(differences, [0.025, 0.975])
        rows.append({
            "Benchmark": benchmark,
            "Diferencia media": np.mean(differences),
            "IC inferior": interval[0],
            "IC superior": interval[1],
            "Proporción positiva": np.mean(differences > 0),
        })
    return rows


def run_block_sensitivity(close_returns):
    """Conserva el orden de bloques y reinicia default_rng(42) para cada uno."""
    draws_by_block = {}
    rows = []
    for block_size in [5, 10, 20, 40, 60]:
        draws = bootstrap_sharpe_differences(close_returns, block_size)
        draws_by_block[block_size] = draws
        for summary in summarize_differences(draws):
            rows.append({
                "Block size": block_size,
                "Benchmark": summary["Benchmark"],
                "IC inferior": summary["IC inferior"],
                "IC superior": summary["IC superior"],
                "Proporción positiva": summary["Proporción positiva"],
            })
        print(f"Sensibilidad de cierre: bloque {block_size}, 2.000 réplicas completadas.", flush=True)
    return pd.DataFrame(rows), pd.concat(draws_by_block, names=["Block_size", "Replica"])


def run_experiment(csv_path):
    """Calcula los retornos locales y reproduce los siete experimentos originales."""
    # Llama una función: no ejecuta main() ni escribe archivos de backtesting.
    backtests = run_backtest_experiment(csv_path)
    close_returns = backtests["paired_test_returns_close"]
    open_returns = backtests["paired_test_returns_open"]

    # Orden original: principal de cierre, sensibilidades de cierre, principal de apertura.
    close_draws = bootstrap_sharpe_differences(close_returns, block_size=20)
    print("Bootstrap principal de cierre: 2.000 réplicas completadas.", flush=True)
    block_summary, block_draws = run_block_sensitivity(close_returns)
    open_draws = bootstrap_sharpe_differences(open_returns, block_size=20)
    print("Bootstrap principal de apertura: 2.000 réplicas completadas.", flush=True)

    rows = []
    for engine, draws in [("close", close_draws), ("open", open_draws)]:
        for summary in summarize_differences(draws):
            rows.append({"Motor": engine, **summary})
    return {
        "bootstrap_summary": pd.DataFrame(rows),
        "bootstrap_draws": pd.concat(
            {"close": close_draws, "open": open_draws}, names=["Motor", "Replica"]
        ),
        "bootstrap_block_sensitivity_close": block_summary,
        "bootstrap_block_draws_close": block_draws,
    }


def read_result(path, name):
    """Lee todas las réplicas sin ordenar ni descartar filas y restaura su índice."""
    options = {"float_precision": "round_trip"}
    if name in {"bootstrap_draws", "bootstrap_block_draws_close"}:
        options["index_col"] = [0, 1]
    return pd.read_csv(path, **options)


def verify_reference(tables, output_dir, reference_dir):
    """Comprueba cada réplica y los resúmenes con igualdad numérica exacta."""
    comparison = {}
    for name, calculated in tables.items():
        generated_path = output_dir / f"{name}.csv"
        reference_path = reference_dir / f"{name}.csv"
        saved = read_result(generated_path, name)
        reference = read_result(reference_path, name)
        record = {
            "rows": len(calculated), "columns": list(calculated.columns),
            "index_names": list(calculated.index.names),
        }
        if isinstance(calculated.index, pd.MultiIndex):
            record["replica_rows_checked"] = len(calculated)
            record["sharpe_differences_checked"] = calculated.size
        try:
            # check_like=False conserva orden; check_exact=True no admite tolerancia.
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
        comparison[f"{name}.csv"] = record

    (output_dir / "comparison.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    failed = [name for name, record in comparison.items() if not record["exact_match"]]
    if failed:
        raise SystemExit("Discrepancias con la referencia: " + ", ".join(failed))
    print("Coincidencia exacta en las cuatro tablas, incluidas todas las réplicas y su orden.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-reference", action="store_true",
        help="Compara cada réplica y los resúmenes con reports/reference/ sin modificarla.",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output_dir = root / "reports/generated/bootstrap"
    # Una verificación antigua no debe quedar asociada a una nueva ejecución fallida.
    comparison_path = output_dir / "comparison.json"
    if comparison_path.exists():
        comparison_path.unlink()
    tables = run_experiment(root / "data/raw/SPY_2005_2026.csv")
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(
            output_dir / f"{name}.csv", index=isinstance(table.index, pd.MultiIndex),
            float_format="%.17g", lineterminator="\n",
        )
    print("Tablas guardadas en reports/generated/bootstrap/.")
    if args.verify_reference:
        verify_reference(tables, output_dir, root / "reports/reference")


if __name__ == "__main__":
    main()
