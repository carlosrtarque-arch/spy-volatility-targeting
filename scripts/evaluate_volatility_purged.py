"""Evaluación de volatilidad con ventanas futuras contenidas en cada periodo.

Ejecutar: python -m scripts.evaluate_volatility_purged [--verify-reference]
Conserva modelos y calibraciones originales; solo excluye etiquetas de validation.
"""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal, assert_index_equal

from scripts.evaluate_volatility import calculate_volatilities, evaluate_validation, read_result


def future_window_dates(calendar, window=20):
    """Mapea t a las sesiones t+1 y t+20 antes de filtrar ninguna observación."""
    if calendar.hasnans or not calendar.is_unique or not calendar.is_monotonic_increasing:
        raise ValueError("El calendario del CSV debe ser único, completo y estar ordenado.")
    dates = pd.Series(calendar, index=calendar)
    positions = pd.Series(range(len(calendar)), index=calendar)
    return pd.DataFrame({
        "Origin_position": positions,
        "Label_start": dates.shift(-1),
        "Label_end": dates.shift(-window),
        "Label_end_position": positions.shift(-window),
    })


def audit_validation_windows(observations, windows):
    """Registra la decisión para cada etiqueta y comprueba las ventanas retenidas."""
    periods = {
        "2017-2019": ("2017-01-01", "2019-12-31"),
        "2020": ("2020-01-01", "2020-12-31"),
    }
    audits, counts, checks = {}, [], {}
    for period, (start, end) in periods.items():
        dates = observations.xs(period, level="Periodo").index
        audit = windows.loc[dates].copy()
        audit["Period_start"] = pd.Timestamp(start)
        audit["Period_end"] = pd.Timestamp(end)
        complete = audit["Label_start"].notna() & audit["Label_end"].notna()
        included = (complete & audit["Label_start"].ge(start) & audit["Label_end"].le(end))
        audit["Included"] = included
        audit["Exclusion_reason"] = ""
        audit.loc[~complete, "Exclusion_reason"] = "incomplete_future_window"
        audit.loc[complete & ~included, "Exclusion_reason"] = "outside_period"
        retained = audit.loc[included]
        excluded = audit.loc[~included]
        if retained.empty:
            raise ValueError(f"No quedan etiquetas válidas en {period}.")
        positions = retained["Label_end_position"] - retained["Origin_position"]
        if not positions.eq(20).all():
            raise AssertionError("Una ventana retenida no tiene 20 sesiones futuras.")
        violations = int((retained["Label_end"].gt(end) |
                          retained["Label_start"].lt(start)).sum())
        if violations or not retained["Label_end"].notna().all():
            raise AssertionError(f"Una etiqueta de {period} cruza su frontera temporal.")
        # La igualdad en la frontera se admite: termina dentro del periodo.
        boundary_rows = audit["Label_end"].eq(end)
        if not audit.loc[boundary_rows, "Included"].all():
            raise AssertionError("Se ha excluido una ventana que termina justo en la frontera.")
        counts.append({
            "Periodo": period,
            "Original": len(audit), "Corregidas": len(retained), "Excluidas": len(excluded),
            "Primera fecha retenida": retained.index.min(),
            "Ultima fecha retenida": retained.index.max(),
            "Maximo fin de etiqueta retenida": retained["Label_end"].max(),
            "Limite del periodo": pd.Timestamp(end),
            "Primera fecha excluida": excluded.index.min(),
            "Ultima fecha excluida": excluded.index.max(),
            "Maximo fin de etiqueta excluida": excluded["Label_end"].max(),
        })
        checks[period] = {
            "original_observations": len(audit),
            "retained_observations": len(retained),
            "excluded_observations": len(excluded),
            "complete_windows_only": bool(complete.loc[included].all()),
            "all_horizons_are_20_sessions": bool(positions.eq(20).all()),
            "boundary_violations": violations,
            "period_start": start, "period_end": end,
            "max_retained_label_end": str(retained["Label_end"].max().date()),
            "windows_ending_exactly_at_boundary_kept": int(boundary_rows.sum()),
        }
        audits[period] = audit
    return (pd.concat(audits, names=["Periodo", "Fecha"]),
            pd.DataFrame(counts).set_index("Periodo"), checks)


def compare_errors(original, corrected, counts):
    """Diferencias = corregido menos original; no se busca igualdad entre conjuntos."""
    rows = []
    for period in original.index:
        for model in ["A", "B", "C"]:
            row = {
                "Periodo": period, "Modelo": model,
                "Observaciones originales": int(counts.loc[period, "Original"]),
                "Observaciones corregidas": int(counts.loc[period, "Corregidas"]),
                "Observaciones excluidas": int(counts.loc[period, "Excluidas"]),
            }
            for metric in ["MAE", "RMSE"]:
                before = original.loc[period, f"{metric} {model}"]
                after = corrected.loc[period, f"{metric} {model}"]
                row[f"{metric} original"] = before
                row[f"{metric} corregido"] = after
                row[f"Diferencia {metric}"] = after - before
            rows.append(row)
    return pd.DataFrame(rows)


def run_experiment(csv_path):
    """Calcula predicciones originales y después excluye las ventanas que cruzan."""
    data = pd.read_csv(csv_path, index_col="Date", parse_dates=["Date"])
    windows = future_window_dates(data.index)
    volatility = calculate_volatilities(data["Adj Close"]).dropna()
    train = volatility.loc["2005-01-01":"2016-12-31"]
    train_mean = train["past_volatility"].mean()
    original_errors, original_observations = evaluate_validation(volatility, train_mean)

    audit, counts, temporal_checks = audit_validation_windows(original_observations, windows)
    retained_index = audit.loc[audit["Included"]].index
    retained_dates = retained_index.get_level_values("Fecha")
    corrected_errors, corrected_observations = evaluate_validation(
        volatility.loc[retained_dates], train_mean
    )
    assert_index_equal(corrected_observations.index, retained_index, exact=True)
    assert_frame_equal(
        corrected_observations, original_observations.loc[retained_index], check_exact=True
    )
    # Comprobación independiente de los extremos mediante posiciones del CSV completo.
    retained = audit.loc[audit["Included"]]
    origins = data.index.get_indexer(retained_dates)
    if (origins < 0).any():
        raise AssertionError("Una fecha evaluada no pertenece al CSV.")
    if not (retained["Label_start"].to_numpy() == data.index.take(origins + 1).to_numpy()).all():
        raise AssertionError("El comienzo de una etiqueta no coincide con t+1.")
    if not (retained["Label_end"].to_numpy() == data.index.take(origins + 20).to_numpy()).all():
        raise AssertionError("El fin de una etiqueta no coincide con t+20.")

    comparison = compare_errors(original_errors, corrected_errors, counts)
    verification = {
        "input_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "reference_verification_performed": False,
        "reference_errors_sha256": None,
        "window_sessions": 20, "lambda": 0.94, "trading_days": 252,
        "train_start": "2005-01-01", "train_end": "2016-12-31",
        "train_observations_for_constant_forecast": len(train),
        "constant_forecast_train_mean": float(train_mean),
        "original_errors_match_reference_exactly": None,
        "original_predictions_match_reference_exactly": None,
        "retained_predictions_and_labels_unchanged": True,
        "retained_dates_match_purge_decisions_exactly": True,
        "window_endpoints_match_full_csv_positions": True,
        "total_boundary_violations": sum(c["boundary_violations"] for c in temporal_checks.values()),
        "periods": temporal_checks,
    }
    tables = {
        "validation_errors_purged": corrected_errors,
        "validation_error_comparison": comparison,
        "validation_counts": counts,
        "label_windows_audit": audit,
        "validation_observations_purged": corrected_observations,
    }
    original_evaluation = {
        "validation_errors": original_errors,
        "validation_observations": original_observations,
    }
    return tables, verification, original_evaluation


def verify_reference(original_evaluation, reference_dir):
    """Verifica por separado la evaluación original; no calcula resultados corregidos."""
    for name, calculated in original_evaluation.items():
        reference = read_result(reference_dir / f"{name}.csv", name)
        assert_frame_equal(calculated, reference, check_exact=True)
    return {
        "reference_verification_performed": True,
        "reference_errors_sha256": hashlib.sha256(
            (reference_dir / "validation_errors.csv").read_bytes()
        ).hexdigest(),
        "original_errors_match_reference_exactly": True,
        "original_predictions_match_reference_exactly": True,
    }


def write_readme(output_dir, tables, verification):
    """Documenta esta revisión metodológica y sus resultados, sin informe final."""
    counts = tables["validation_counts"]
    comparison = tables["validation_error_comparison"]
    count_rows = ["| Periodo | Originales | Corregidas | Excluidas | Máximo fin retenido |",
                  "|---|---:|---:|---:|---|"]
    for period, row in counts.iterrows():
        count_rows.append(f"| {period} | {row['Original']} | {row['Corregidas']} | {row['Excluidas']} | "
                          f"{row['Maximo fin de etiqueta retenida'].date()} |")
    metric_rows = ["| Periodo | Modelo | MAE original | MAE corregido | RMSE original | RMSE corregido |",
                   "|---|---|---:|---:|---:|---:|"]
    for _, row in comparison.iterrows():
        metric_rows.append(f"| {row['Periodo']} | {row['Modelo']} | {row['MAE original']:.9f} | "
                           f"{row['MAE corregido']:.9f} | {row['RMSE original']:.9f} | {row['RMSE corregido']:.9f} |")
    text = "\n".join([
        "# Evaluación de volatilidad con exclusión de etiquetas que cruzan periodos", "",
        "## Disponibilidad y verificación",
        "",
        "La reproducción normal usa un CSV local compatible obtenido de forma autorizada y",
        "regenera todas las salidas, sin referencias. `validation_observations_purged.csv`",
        "contiene series diarias y permanece local, excluido de Git. Las tablas agregadas,",
        "los registros y las figuras también son salidas locales y no se distribuyen en esta edición.",
        "",
        "Para `--verify-reference` se necesitan las referencias privadas originales",
        "`reports/reference/validation_observations.csv` y `reports/reference/validation_errors.csv`.",
        "Esta edición pública no distribuye ningún archivo de referencia numérica. Los hashes",
        "no sustituyen esos CSV en el verificador existente. La verificación individual",
        "de sensibilidad a costes también necesita su referencia privada; la completa",
        "mediante `scripts.reproduce --verify-reference` requiere el archivo privado completo.",
        "",
        "Los tests no necesitan datos históricos. Las figuras pueden regenerarse después de",
        "los experimentos, utilizando las series y réplicas locales. Todas las figuras",
        "y los resultados generados permanecen locales y excluidos de Git.",
        "Consulte la [política de datos](../../../data/README.md).",
        "",
        "Esta nota no cambia métodos ni resultados. El script puede regenerar este README;",
        "la política mantenida está en el README principal y en data/README.md. Preserve los",
        "registros de hashes antes de ejecutar: el modo normal retira `comparison.json`",
        "antiguos en los experimentos que los generan. Las comprobaciones descritas debajo",
        "corresponden a esta ejecución; la comparación con referencias solo se realiza",
        "al solicitar `--verify-reference` y disponer de sus archivos privados.",
        "",
        "Ejecución desde la raíz: `python -m scripts.evaluate_volatility_purged`.", "",
        "La ejecución normal no consulta `reports/reference/`: los resultados originales",
        "de la comparación también se calculan con el CSV local. Para comprobar además",
        "esos errores y predicciones contra la línea base, ejecutar:",
        "`python -m scripts.evaluate_volatility_purged --verify-reference`.",
        "En `temporal_verification.json`, `reference_verification_performed` indica si",
        "se realizó esa comprobación; los indicadores contra la referencia son null",
        "cuando no se solicita, sin atribuirles una verificación no ejecutada.", "",
        "La etiqueta en t utiliza los retornos t+1 a t+20. Se calcula su fecha final",
        "desplazando 20 posiciones en el calendario completo del CSV, antes de filtrar",
        "o eliminar NaN; no se restan días naturales. Solo se conservan ventanas completas",
        "contenidas en 2017–2019 o en 2020, admitiendo el último día del periodo.", "",
        "Se reutilizan `calculate_volatilities` y `evaluate_validation`. A sigue siendo",
        "la volatilidad histórica de 20 sesiones; C sigue usando EWMA 0,94. B conserva",
        "la media original de volatilidad pasada de train (2005–2016):",
        f"`{verification['constant_forecast_train_mean']:.17g}`. No se recalibra tras excluir filas.", "",
        *count_rows, "", *metric_rows, "",
        "Las diferencias se deben al cambio del conjunto de evaluación, no a un ajuste",
        "de los modelos. Los decimales de esta tabla son de presentación; los cinco CSV",
        "se guardan con 17 cifras significativas, sin redondeo previo. Las diferencias",
        "de `validation_error_comparison.csv` son corregido menos original.", "",
        ("Referencia: errores y predicciones sin exclusión coinciden exactamente con la línea base."
         if verification["reference_verification_performed"] else
         "Referencia: comprobación no solicitada; no se han consultado sus archivos."),
        "En las filas retenidas, A/B/C y las etiquetas conservan",
        "exactamente sus valores. Los extremos se contrastan con las posiciones t+1 y",
        "t+20 del CSV. No queda ninguna ventana incompleta ni cruce de frontera:",
        f"**{verification['total_boundary_violations']} infracciones**. Se admiten las ventanas que terminan exactamente en la frontera.", "",
        "`label_windows_audit.csv` conserva las fechas, posiciones, límites y decisión",
        "de cada observación original; `validation_observations_purged.csv` contiene",
        "las predicciones y etiquetas retenidas. `validation_counts.csv` registra los",
        "recuentos y extremos; `validation_errors_purged.csv`, los errores corregidos.",
        "`temporal_verification.json` registra los controles y hashes de entrada.", "",
        "Las etiquetas próximas siguen solapándose; esta revisión corrige exclusivamente",
        "su cruce entre periodos. No se optimizan modelos ni se cambian los experimentos",
        "de backtesting o bootstrap. Las referencias privadas no se modifican.", "",
    ])
    (output_dir / "README.md").write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-reference", action="store_true",
        help="Comprueba además la evaluación original contra reports/reference/.",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output_dir = root / "reports/generated/volatility_purged"
    verification_path = output_dir / "temporal_verification.json"
    if verification_path.exists():
        verification_path.unlink()
    tables, verification, original_evaluation = run_experiment(root / "data/raw/SPY_2005_2026.csv")
    if args.verify_reference:
        verification.update(verify_reference(original_evaluation, root / "reports/reference"))
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output_dir / f"{name}.csv", index=name != "validation_error_comparison",
                     float_format="%.17g", lineterminator="\n")
    verification_path.write_text(
        json.dumps(verification, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_readme(output_dir, tables, verification)
    print(tables["validation_counts"][["Original", "Corregidas", "Excluidas"]].to_string())
    print("Ventanas retenidas con cruce de frontera: 0.")
    print("Resultados guardados en reports/generated/volatility_purged/.")


if __name__ == "__main__":
    main()
