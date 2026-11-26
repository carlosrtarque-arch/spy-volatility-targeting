"""Figuras del informe a partir de CSV ya generados, sin ejecutar experimentos.

Ejecutar: python -m scripts.generate_figures
"""

import hashlib
import json
import os
from pathlib import Path
import tempfile


def file_record(path, root):
    return {
        "path": path.relative_to(root).as_posix(),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "bytes": path.stat().st_size,
    }


def load_inputs(root):
    """Lee solo resultados generados; no corrige, rellena ni elimina datos."""
    import numpy as np
    import pandas as pd
    from pandas.testing import assert_index_equal

    generated = root / "reports/generated"
    paths = {
        "observations": generated / "volatility_purged/validation_observations_purged.csv",
        "counts": generated / "volatility_purged/validation_counts.csv",
        "windows": generated / "volatility_purged/label_windows_audit.csv",
        "capital_open": generated / "backtests/test_capital_open.csv",
        "capital_close": generated / "backtests/test_capital_close.csv",
        "draws": generated / "bootstrap/bootstrap_draws.csv",
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Falta el resultado generado: {path.relative_to(root)}")
    sources = {key: file_record(path, root) for key, path in paths.items()}
    observations = pd.read_csv(paths["observations"], parse_dates=["Fecha"], float_precision="round_trip")
    counts = pd.read_csv(paths["counts"], index_col="Periodo")
    windows = pd.read_csv(paths["windows"], parse_dates=["Fecha", "Label_end", "Period_end"])
    volatility = observations.loc[observations["Periodo"].eq("2020")].set_index("Fecha")
    retained = windows.loc[windows["Periodo"].eq("2020") & windows["Included"]].set_index("Fecha")
    assert_index_equal(volatility.index, retained.index, exact=True)
    if len(volatility) != counts.loc["2020", "Corregidas"]:
        raise AssertionError("El número de observaciones de 2020 no coincide con el recorte documentado.")
    if not retained["Label_end"].notna().all() or not retained["Label_end"].le("2020-12-31").all():
        raise AssertionError("Hay una etiqueta representada que cruza el cierre de 2020.")
    capital_open = pd.read_csv(paths["capital_open"], index_col="Fecha", parse_dates=["Fecha"], float_precision="round_trip")
    capital_close = pd.read_csv(paths["capital_close"], index_col="Fecha", parse_dates=["Fecha"], float_precision="round_trip")
    assert_index_equal(capital_open.index, capital_close.index, exact=True)
    draws_all = pd.read_csv(paths["draws"], float_precision="round_trip")
    draws = draws_all.loc[draws_all["Motor"].eq("open")].set_index("Replica")
    if list(draws.index) != list(range(2000)):
        raise AssertionError("Se esperan las 2.000 réplicas de apertura en su orden original.")
    for name, frame, columns in [
        ("volatility", volatility, ["A", "B", "C", "observed"]),
        ("capital_open", capital_open, ["VT", "BH", "Fija"]),
        ("capital_close", capital_close, ["VT", "BH", "Fija"]),
        ("draws", draws, ["VT_minus_BH", "VT_minus_Fija"]),
    ]:
        if frame.empty or not frame.index.is_unique or not frame.index.is_monotonic_increasing:
            raise ValueError(f"Índice vacío, duplicado o desordenado en {name}.")
        if not np.isfinite(frame[columns].to_numpy()).all():
            raise ValueError(f"Datos ausentes o no finitos en {name}; no se omitirán filas.")
    if not (volatility.index.year == 2020).all():
        raise AssertionError("La figura de volatilidad contiene fechas fuera de 2020.")
    if not ((capital_open.index >= "2021-01-01") & (capital_open.index <= "2026-10-30")).all():
        raise AssertionError("Las curvas de capital contienen fechas fuera del test.")
    selection = {
        "volatility": {
            "source_rows": len(observations), "selection": "Periodo == 2020",
            "plotted_rows": len(volatility),
            "excluded_by_previous_purge": int(counts.loc["2020", "Excluidas"]),
            "remaining_label_boundary_violations": 0,
            "max_label_end": str(retained["Label_end"].max().date()),
        },
        "bootstrap": {"source_rows": len(draws_all), "selection": "Motor == open",
                      "plotted_replicas_per_distribution": len(draws)},
    }
    return {"volatility": volatility, "capital_open": capital_open,
            "capital_close": capital_close, "draws": draws}, paths, sources, selection


def style_axes(ax):
    from matplotlib.ticker import MaxNLocator
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#AAB2BC")
    ax.tick_params(colors="#354252", labelsize=10.5, length=3)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E1E6EB", linewidth=0.7)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))


def figure_heading(fig, title, subtitle, note, left=0.12):
    fig.text(left, 0.95, title, fontsize=16, fontweight="bold", va="top", color="#172B40")
    fig.text(left, 0.883, subtitle, fontsize=11, va="top", color="#526170")
    fig.text(left, 0.045, note, fontsize=11, va="bottom", color="#526170", linespacing=1.35)


def single_axes(plt):
    # Tamaño pensado para conservar texto legible al insertar a 162 mm en A4.
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    fig.subplots_adjust(left=0.12, right=0.97, top=0.73, bottom=0.25)
    style_axes(ax)
    return fig, ax


def checked_line(ax, dates, values, column, **style):
    """Comprueba que Matplotlib recibe todos los valores originales, sin transformar."""
    import numpy as np
    line, = ax.plot(dates, values, **style)
    np.testing.assert_array_equal(line.get_xdata(orig=True), dates.to_numpy())
    np.testing.assert_array_equal(line.get_ydata(orig=True), values.to_numpy())
    return {"source_column": column, "points": len(values),
            "first_date": str(dates.min().date()), "last_date": str(dates.max().date()),
            "plot_values_and_dates_exact": True}


def check_visible_data(ax, dates, values):
    """Evita que los límites gráficos recorten observaciones."""
    from matplotlib.dates import date2num
    left, right = ax.get_xlim()
    bottom, top = ax.get_ylim()
    if not (left <= date2num(dates.min()) <= date2num(dates.max()) <= right):
        raise AssertionError("El eje temporal recorta fechas.")
    if not (bottom <= values.min() <= values.max() <= top):
        raise AssertionError("El eje vertical recorta valores.")


def format_capital_axes(ax, dates):
    import pandas as pd
    from matplotlib.dates import DateFormatter, YearLocator
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_locator(YearLocator())
    ax.xaxis.set_major_formatter(DateFormatter("%Y"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    ax.set_xlim(pd.Timestamp("2021-01-01"), dates.max())
    ax.set_xlabel("Date", labelpad=10)
    ax.set_ylabel("Capital (USD)", labelpad=10)
    ax.margins(y=0.08)


def plot_volatility(plt, data, colors):
    import pandas as pd
    from matplotlib.dates import DateFormatter, MonthLocator
    from matplotlib.ticker import PercentFormatter
    fig, ax = single_axes(plt)
    lines = []
    for column, label, color, linestyle, width in [
        ("observed", "Observed future (t+1 to t+20)", colors["observed"], "-", 2.1),
        ("A", "A · Historical (20 sessions)", colors["BH"], "--", 1.5),
        ("B", "B · Train mean", colors["Fija"], ":", 1.8),
        ("C", "C · EWMA (λ = 0.94)", colors["VT"], "-", 1.7),
    ]:
        lines.append(checked_line(ax, data.index, data[column], column,
                                 label=label, color=color, linestyle=linestyle, linewidth=width))
    ax.set_xlim(pd.Timestamp("2020-01-01"), pd.Timestamp("2020-12-31"))
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(MonthLocator(bymonth=[1, 3, 5, 7, 9, 11]))
    ax.xaxis.set_major_formatter(DateFormatter("%m/%Y"))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_xlabel("Prediction date (t)", labelpad=10)
    ax.set_ylabel("Annualized volatility", labelpad=10)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.025), ncol=2, frameon=False,
              fontsize=10.5, borderaxespad=0)
    figure_heading(
        fig, "SPY 2020: future volatility and forecasts",
        "Indexed at prediction date t; future volatility is observed later.",
        f"{len(data)} retained dates · {data.index.min():%d %b}–{data.index.max():%d %b %Y} · complete windows only.\n"
        "20 boundary-crossing dates excluded; labels end by 31 Dec 2020.",
    )
    for column in ["observed", "A", "B", "C"]:
        check_visible_data(ax, data.index, data[column])
    return fig, {"series": lines, "additional_plot_omissions": 0}


def plot_capital(plt, opened, closed, colors, compare_execution=False):
    fig, ax = single_axes(plt)
    if compare_execution:
        specifications = [
            (closed, "VT", "Theoretical close", colors["observed"], "--"),
            (opened, "VT", "Next open", colors["VT"], "-"),
        ]
        title = "Volatility targeting: execution timing"
    else:
        specifications = [(opened, name, label, colors[name], "-") for name, label in [
            ("VT", "Volatility targeting"), ("BH", "Buy and hold"), ("Fija", "Fixed exposure (train)")]]
        title = "Strategy capital: next-open execution"
    lines = []
    for frame, column, label, color, linestyle in specifications:
        record = checked_line(ax, frame.index, frame[column], column, label=label,
                              color=color, linestyle=linestyle, linewidth=1.9)
        record["source_table"] = "test_capital_close.csv" if frame is closed else "test_capital_open.csv"
        lines.append(record)
    ax.axhline(10000, color="#98A2AD", linewidth=1, linestyle=":", label="Reference: USD 10,000", zorder=0)
    format_capital_axes(ax, opened.index)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.025), ncol=2, frameon=False,
              fontsize=10.5, borderaxespad=0)
    figure_heading(
        fig, title, "Test period: Jan 2021–Oct 2026 · capital in USD",
        "Rebased to USD 10,000; full-history positions and costs retained.\n"
        "The first saved point includes the first test-session return.",
    )
    for frame, column, *_ in specifications:
        check_visible_data(ax, frame.index, frame[column])
    return fig, {"series": lines, "reference_line_usd": 10000, "additional_plot_omissions": 0}


def plot_bootstrap(plt, draws, colors):
    import numpy as np
    from matplotlib.ticker import MaxNLocator
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 5.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.10, right=0.98, top=0.69, bottom=0.28, wspace=0.16)
    # Binning exclusivamente gráfico: 60 intervalos, como en las figuras exploratorias.
    columns = ["VT_minus_BH", "VT_minus_Fija"]
    edges = np.histogram_bin_edges(draws[columns].to_numpy().ravel(), bins=60)
    histograms = []
    for ax, column, title, color in zip(axes, columns, ["VT − Buy and hold", "VT − Fixed exposure"],
                                       [colors["BH"], colors["Fija"]]):
        style_axes(ax)
        values = draws[column].to_numpy()
        counts, actual_edges, _ = ax.hist(values, bins=edges, color=color, edgecolor="white",
                                          linewidth=0.35, label="Bootstrap replications")
        expected, _ = np.histogram(values, bins=edges)
        np.testing.assert_array_equal(counts, expected)
        np.testing.assert_array_equal(actual_edges, edges)
        if counts.sum() != len(values):
            raise AssertionError("El histograma omite réplicas.")
        ax.axvline(0, color=colors["observed"], linestyle="--", linewidth=1.4, label="Zero difference")
        ax.set_title(title, fontsize=13, pad=40)
        ax.set_xlabel("Annualized Sharpe difference", labelpad=10)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), frameon=False,
                  fontsize=9.5, borderaxespad=0)
        histograms.append({"source_column": column, "replicas": len(values),
                           "first_replica": int(draws.index[0]), "last_replica": int(draws.index[-1]),
                           "histogram_count": int(counts.sum()), "bin_count": len(edges) - 1,
                           "histogram_matches_source": True})
    axes[0].set_ylabel("Replications", labelpad=10)
    figure_heading(
        fig, "Bootstrap: VT Sharpe differences",
        f"Next-open execution · {len(draws):,} joint replications per comparison",
        "Joint resampling of historical returns; the dashed line marks zero.\n"
        "Resampling frequencies are not probabilities of future superiority.", left=0.10,
    )
    return fig, {"distributions": histograms, "shared_bin_edges": edges.tolist(),
                 "additional_plot_omissions": 0}


def generate_figures(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frames, paths, sources, selection = load_inputs(root)
    output = root / "reports/figures"
    output.mkdir(parents=True, exist_ok=True)
    colors = {"VT": "#0072B2", "BH": "#D55E00", "Fija": "#009E73", "observed": "#303B49"}
    style = {
        "font.family": "DejaVu Sans", "font.size": 11.5, "axes.labelsize": 12,
        "axes.labelcolor": "#354252", "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "svg.hashsalt": "quant-trading-figures",
        # No simplificación geométrica de las líneas ni suavizado de las series.
        "path.simplify": False,
    }
    manifest = {"sources": sources, "selections": selection, "png_dpi": 300,
                "colors": colors, "figures": {}}
    with plt.rc_context(style):
        builders = [
            ("01_spy_volatility_2020", lambda: plot_volatility(plt, frames["volatility"], colors)),
            ("02_capital_strategies_open", lambda: plot_capital(plt, frames["capital_open"], frames["capital_close"], colors)),
            ("03_vt_execution_comparison", lambda: plot_capital(plt, frames["capital_open"], frames["capital_close"], colors, True)),
            ("04_bootstrap_sharpe_open", lambda: plot_bootstrap(plt, frames["draws"], colors)),
        ]
        for name, build in builders:
            fig, checks = build()
            try:
                files = []
                for extension in ["png", "svg"]:
                    path = output / f"{name}.{extension}"
                    metadata = {"Date": None, "Creator": "quant-trading"} if extension == "svg" else {"Software": "quant-trading / Matplotlib"}
                    fig.savefig(path, dpi=300, metadata=metadata)
                    files.append(file_record(path, root))
                manifest["figures"][name] = {"checks": checks, "files": files}
                print(f"Creada: reports/figures/{name}.png y .svg", flush=True)
            finally:
                plt.close(fig)
    for key, path in paths.items():
        if file_record(path, root) != sources[key]:
            raise AssertionError(f"Ha cambiado una fuente de datos: {path}")
    manifest["source_files_unchanged"] = True
    (output / "figure_checks.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main():
    root = Path(__file__).resolve().parents[1]
    # Caché gráfica aislada; importar este módulo no carga Matplotlib ni crea archivos.
    previous = os.environ.get("MPLCONFIGDIR")
    with tempfile.TemporaryDirectory(prefix="quant-figures-") as cache:
        if not Path(cache).resolve().is_relative_to(Path(tempfile.gettempdir()).resolve()):
            raise ValueError("La caché temporal no está dentro del directorio temporal.")
        os.environ["MPLCONFIGDIR"] = cache
        try:
            generate_figures(root)
        finally:
            if previous is None:
                os.environ.pop("MPLCONFIGDIR", None)
            else:
                os.environ["MPLCONFIGDIR"] = previous


if __name__ == "__main__":
    main()
