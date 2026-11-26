"""Coordina los cinco experimentos sin modificar sus implementaciones.

Ejecutar: python -m scripts.reproduce [--verify-reference]
"""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


def experiment_plan():
    """Orden de ejecución e interfaces públicas ya existentes."""
    return [
        ("scripts.evaluate_volatility", "volatility"),
        ("scripts.evaluate_volatility_purged", "volatility_purged"),
        ("scripts.run_backtests", "backtests"),
        ("scripts.run_bootstrap", "bootstrap"),
        ("scripts.run_sensitivity", "sensitivity"),
    ]


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def file_record(path, root):
    return {
        "path": path.relative_to(root).as_posix(),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "bytes": path.stat().st_size,
    }


def environment_versions():
    versions = {}
    for name in ["numpy", "pandas", "matplotlib", "scipy", "yfinance", "pytest"]:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {
        "python": platform.python_version(), "executable": sys.executable,
        "platform": platform.platform(), "dependencies": versions,
    }


def documented_parameters():
    """Registro descriptivo del código existente; no configura los experimentos."""
    return {
        "train": ["2005-01-01", "2016-12-31"],
        "validation": ["2017-01-01", "2020-12-31"],
        "validation_subperiods": ["2017-2019", "2020"],
        "test": ["2021-01-01", "2026-10-30"],
        "window_sessions": 20, "ewma_lambda": 0.94, "trading_days": 252,
        "target_volatility": 0.15, "weight_bounds": [0, 1],
        "transaction_cost": 0.001, "initial_capital": 10000, "risk_free_rate": 0,
        "fixed_exposure_calibration": "train returns only",
        "ewma_train_sensitivity": [0.80, 0.90, 0.94, 0.97, 0.99],
        "bootstrap_seed": 42, "bootstrap_simulations_per_experiment": 2000,
        "bootstrap_primary_block_size": 20,
        "bootstrap_close_block_sizes": [5, 10, 20, 40, 60],
        "bootstrap_quantiles": [0.025, 0.975],
        "bootstrap_rng_reset": "before each engine's primary bootstrap and each close block size",
        "transaction_cost_sensitivity": [0, 0.0005, 0.001, 0.0025],
        "purged_validation_rule": "full t+1..t+20 window within the evaluation subperiod",
        "parameter_source": "descriptive values in unchanged experiment scripts; not runner overrides",
    }


def save_manifest(path, manifest):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def execute_module(command, root, log_path):
    """Muestra y conserva stdout/stderr, incluidos los tracebacks del proceso hijo."""
    environment = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    with log_path.open("w", encoding="utf-8") as log:
        with subprocess.Popen(
            command, cwd=root, env=environment, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8",
        ) as process:
            try:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                return process.wait()
            except BaseException:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                raise


def run_experiments(root, output_dir, verify_reference=False):
    """Ejecuta en serie, registra cada estado y se detiene ante el primer fallo."""
    manifest_path = output_dir / "manifest.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for module, folder in experiment_plan():
        command = [sys.executable, "-u", "-m", module]
        if verify_reference:
            command.append("--verify-reference")
        records.append({
            "module": module, "command": command, "status": "pending",
            "source": file_record(root / (module.replace(".", "/") + ".py"), root),
            "results_directory": f"reports/generated/{folder}",
            "log": f"{module.rsplit('.', 1)[1]}.log",
        })
    manifest = {
        "started_at_utc": timestamp(), "finished_at_utc": None,
        "status": "running", "verify_reference": verify_reference,
        "environment": environment_versions(), "parameters": documented_parameters(),
        "input": file_record(root / "data/raw/SPY_2005_2026.csv", root),
        "financial_sources": [file_record(p, root) for p in sorted((root / "src").glob("*.py"))],
        "runner": file_record(Path(__file__).resolve(), root),
        "modules": records,
    }
    save_manifest(manifest_path, manifest)
    for number, record in enumerate(records, start=1):
        module = record["module"]
        print(f"[{number}/{len(records)}] Iniciando {module}", flush=True)
        record.update(status="running", started_at_utc=timestamp())
        save_manifest(manifest_path, manifest)
        try:
            returncode = execute_module(record["command"], root, output_dir / record["log"])
            record.update(returncode=returncode, finished_at_utc=timestamp())
            if returncode:
                record["error_output"] = (output_dir / record["log"]).read_text(encoding="utf-8")
                raise subprocess.CalledProcessError(returncode, record["command"], output=record["error_output"])
            result_dir = root / record["results_directory"]
            # Solo artefactos producidos por los experimentos; pytest se ejecuta aparte.
            record["result_files"] = [
                file_record(p, root) for p in sorted(result_dir.iterdir())
                if p.is_file() and (p.suffix == ".csv" or p.name in {
                    "comparison.json", "temporal_verification.json"
                })
            ]
        except BaseException as error:
            record.update(status="failed", finished_at_utc=timestamp(), error=str(error))
            manifest.update(status="failed", finished_at_utc=timestamp(), failed_module=module)
            save_manifest(manifest_path, manifest)
            print(f"ERROR: ha fallado {module}: {error}", file=sys.stderr, flush=True)
            raise
        record["status"] = "succeeded"
        save_manifest(manifest_path, manifest)
        print(f"[{number}/{len(records)}] Finalizado correctamente: {module}", flush=True)
    manifest.update(status="succeeded", finished_at_utc=timestamp())
    save_manifest(manifest_path, manifest)
    print("Reproducción completada. Manifiesto: reports/generated/reproduction/manifest.json", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-reference", action="store_true",
                        help="Activa las verificaciones originales en los cinco módulos.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    run_experiments(root, root / "reports/generated/reproduction", args.verify_reference)


if __name__ == "__main__":
    main()
