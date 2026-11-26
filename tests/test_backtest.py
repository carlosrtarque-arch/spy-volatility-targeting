"""Comprobaciones financieras con precios y señales sintéticos.

Convención del motor: la señal se ejecuta al cierre y afecta al retorno
del día siguiente. Los costes se restan del retorno del día de la operación.
Como no se devuelve una columna de costes, se comprueban como bruto - neto.
Los esperados se obtienen de retornos, pesos y patrimonios calculados a mano.
"""

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_index_equal, assert_series_equal

from src.backtest import backtest_with_weights
from src.strategies import calculate_pretrade_weight


RETORNO_ACTIVO = "Rentabilidad diaria de SPY"
OBJETIVO = "Exposicion deseada al cierre"
EXPOSICION = "Exposicion aplicada al retorno diario"
PRETRADE = "Peso despues del movimiento del precio"
TURNOVER = "Volumen relativo negociado"
NETO = "Rentabilidad diaria despues de costes"
CAPITAL = "Evolución del capital"


def comprobar_columna(resultado, columna, valores):
    """Compara todos los valores y fechas con una serie esperada explícita."""
    esperado = pd.Series(valores, index=resultado.index, name=columna, dtype=float)
    assert_series_equal(resultado[columna], esperado, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("coste", [0.0, 0.001])
def test_cartera_en_efectivo(coste):
    """Sin posición, las oscilaciones del activo no afectan al patrimonio."""
    fechas = pd.date_range("2024-01-01", periods=4)
    precios = pd.Series([100.0, 120.0, 90.0, 108.0], index=fechas)
    pesos = pd.Series(0.0, index=fechas)

    resultado = backtest_with_weights(precios, pesos, transaction_cost=coste)

    for columna in (OBJETIVO, EXPOSICION, PRETRADE, TURNOVER, NETO):
        comprobar_columna(resultado, columna, [0.0, 0.0, 0.0, 0.0])
    comprobar_columna(resultado, CAPITAL, [10000.0] * 4)
    # El bruto de una cartera en efectivo es cero: bruto - neto = costes.
    np.testing.assert_allclose(0.0 - resultado[NETO], 0.0, atol=1e-12)


def test_inversion_total_replica_activo_sin_costes():
    """La primera compra no capta un retorno anterior; después replica el activo."""
    fechas = pd.date_range("2024-01-01", periods=4)
    precios = pd.Series([100.0, 110.0, 99.0, 118.8], index=fechas)
    pesos = pd.Series(1.0, index=fechas)

    resultado = backtest_with_weights(precios, pesos, transaction_cost=0.0)

    comprobar_columna(resultado, RETORNO_ACTIVO, [0.0, 0.1, -0.1, 0.2])
    comprobar_columna(resultado, EXPOSICION, [0.0, 1.0, 1.0, 1.0])
    comprobar_columna(resultado, PRETRADE, [0.0, 1.0, 1.0, 1.0])
    comprobar_columna(resultado, NETO, [0.0, 0.1, -0.1, 0.2])
    comprobar_columna(resultado, CAPITAL, [10000.0, 11000.0, 9900.0, 11880.0])
    assert resultado[[OBJETIVO, EXPOSICION, PRETRADE]].le(1.0).all().all()


def test_inversion_total_cobra_la_compra_inicial():
    """Comprar el 100 % cuesta 0,001 del capital incluso sin retorno inicial."""
    fechas = pd.date_range("2024-01-01", periods=3)
    precios = pd.Series([100.0, 110.0, 99.0], index=fechas)
    pesos = pd.Series(1.0, index=fechas)

    resultado = backtest_with_weights(precios, pesos, transaction_cost=0.001)

    comprobar_columna(resultado, TURNOVER, [1.0, 0.0, 0.0])
    comprobar_columna(resultado, NETO, [-0.001, 0.1, -0.1])
    comprobar_columna(resultado, CAPITAL, [9990.0, 10989.0, 9890.1])
    costes_observados = np.array([0.0, 0.1, -0.1]) - resultado[NETO].to_numpy()
    np.testing.assert_allclose(costes_observados, [0.001, 0.0, 0.0], atol=1e-12)


@pytest.mark.parametrize("coste", [0.0, 0.001, 0.01])
def test_costes_son_tasa_por_turnover_y_neto_es_bruto_menos_costes(coste):
    """Contrasta tasas nulas y positivas usando turnover calculado a mano."""
    fechas = pd.date_range("2024-01-01", periods=4)
    precios = pd.Series([100.0, 110.0, 88.0, 110.0], index=fechas)
    pesos = pd.Series([0.5, 1.0, 0.25, 0.0], index=fechas)

    resultado = backtest_with_weights(precios, pesos, transaction_cost=coste)

    # Brutos: 0, 50 % * 10 %, 100 % * (-20 %), 25 % * 25 %.
    brutos = np.array([0.0, 0.05, -0.2, 0.0625])
    # Pretrade: 0, 55/105 = 11/21, 1, 31.25/106.25 = 5/17.
    turnover_esperado = np.array([0.5, 10 / 21, 0.75, 5 / 17])
    costes_esperados = coste * turnover_esperado
    comprobar_columna(resultado, TURNOVER, turnover_esperado)
    comprobar_columna(resultado, NETO, brutos - costes_esperados)
    np.testing.assert_allclose(
        brutos - resultado[NETO].to_numpy(), costes_esperados, atol=1e-12
    )


def test_senal_al_cierre_solo_afecta_al_retorno_siguiente():
    """Comprar tras una subida del 100 % captura la caída posterior del 50 %."""
    fechas = pd.date_range("2024-01-01", periods=4)
    precios = pd.Series([100.0, 200.0, 100.0, 200.0], index=fechas)
    pesos = pd.Series([0.0, 1.0, 0.0, 0.0], index=fechas)

    resultado = backtest_with_weights(precios, pesos, transaction_cost=0.0)

    comprobar_columna(resultado, RETORNO_ACTIVO, [0.0, 1.0, -0.5, 1.0])
    comprobar_columna(resultado, EXPOSICION, [0.0, 0.0, 1.0, 0.0])
    comprobar_columna(resultado, NETO, [0.0, 0.0, -0.5, 0.0])
    comprobar_columna(resultado, TURNOVER, [0.0, 1.0, 1.0, 0.0])
    comprobar_columna(resultado, CAPITAL, [10000.0, 10000.0, 5000.0, 5000.0])
    # Aplicar la señal al mismo día daría +100 % y 20000, en vez de 5000.
    assert resultado[CAPITAL].iloc[-1] == pytest.approx(5000.0)


def test_cambiar_senales_futuras_no_altera_resultados_pasados():
    """Las señales posteriores tampoco deben contaminar costes ni capital previos."""
    fechas = pd.date_range("2024-01-01", periods=5)
    precios = pd.Series([100.0, 110.0, 99.0, 120.0, 90.0], index=fechas)
    pesos = pd.Series([0.6, 0.6, 0.6, 0.6, 0.6], index=fechas)
    pesos_alternativos = pd.Series([0.6, 0.6, 0.6, 0.0, 1.0], index=fechas)

    original = backtest_with_weights(precios, pesos, transaction_cost=0.001)
    alternativo = backtest_with_weights(
        precios, pesos_alternativos, transaction_cost=0.001
    )

    assert_frame_equal(original.iloc[:3], alternativo.iloc[:3])
    assert original[TURNOVER].iloc[3] != alternativo[TURNOVER].iloc[3]


@pytest.mark.parametrize(
    "peso,retorno,esperado",
    [
        (0.0, 0.1, 0.0),
        (1.0, 0.1, 1.0),
        (1.0, -0.1, 1.0),
        (0.6, 0.1, 33 / 53),
        (0.6, -0.1, 27 / 47),
        (0.6, 0.0, 0.6),
    ],
    ids=["efectivo", "total_subida", "total_caida", "60_subida", "60_caida", "plano"],
)
def test_peso_pretrade_con_patrimonio_calculado_a_mano(peso, retorno, esperado):
    """Con 60 en activo y 40 en efectivo: 66/106 al subir, 54/94 al caer."""
    assert calculate_pretrade_weight(peso, retorno) == pytest.approx(esperado)


def test_peso_pretrade_vectorizado_respeta_fechas():
    """La función auxiliar conserva las fechas al recibir Series."""
    fechas = pd.date_range("2024-01-01", periods=3)
    pesos = pd.Series([0.6, 0.6, 0.0], index=fechas)
    retornos = pd.Series([0.1, -0.1, 0.2], index=fechas)

    resultado = calculate_pretrade_weight(pesos, retornos)

    esperado = pd.Series([33 / 53, 27 / 47, 0.0], index=fechas)
    assert_series_equal(resultado, esperado, rtol=1e-12, atol=1e-12)


def test_turnover_restaura_peso_constante_despues_de_subida_y_caida():
    """Objetivo constante no implica turnover cero cuando hay efectivo."""
    fechas = pd.date_range("2024-01-01", periods=4)
    precios = pd.Series([100.0, 110.0, 99.0, 99.0], index=fechas)
    pesos = pd.Series(0.6, index=fechas)

    resultado = backtest_with_weights(precios, pesos, transaction_cost=0.001)

    # Al subir: vender 33/53 - 3/5 = 6/265 del patrimonio.
    # Al caer: comprar 3/5 - 27/47 = 6/235 del patrimonio.
    comprobar_columna(resultado, PRETRADE, [0.0, 33 / 53, 27 / 47, 0.6])
    comprobar_columna(resultado, TURNOVER, [0.6, 6 / 265, 6 / 235, 0.0])
    comprobar_columna(
        resultado,
        NETO,
        [-0.0006, 0.06 - 0.001 * 6 / 265, -0.06 - 0.001 * 6 / 235, 0.0],
    )


@pytest.mark.parametrize("capital_inicial", [10000.0, 2500.0])
def test_capitalizacion_compuesta_de_retornos_netos(capital_inicial):
    """Incluye compra, ganancia, pérdida y venta final con costes conocidos."""
    fechas = pd.date_range("2024-01-01", periods=4)
    precios = pd.Series([100.0, 110.0, 88.0, 110.0], index=fechas)
    pesos = pd.Series([1.0, 1.0, 1.0, 0.0], index=fechas)

    resultado = backtest_with_weights(
        precios, pesos, transaction_cost=0.001, initial_capital=capital_inicial
    )

    # Factores: compra 0.999; subida 1.1; caída 0.8; subida y venta 1.249.
    netos_esperados = np.array([-0.001, 0.1, -0.2, 0.249])
    comprobar_columna(resultado, NETO, netos_esperados)
    comprobar_columna(
        resultado,
        CAPITAL,
        capital_inicial * np.array([0.999, 1.0989, 0.87912, 1.09802088]),
    )
    np.testing.assert_allclose(
        resultado[CAPITAL].to_numpy(),
        capital_inicial * np.cumprod(1.0 + netos_esperados),
        rtol=1e-12,
        atol=1e-12,
    )


def test_senales_se_alinean_por_fecha_y_no_por_posicion():
    """Reordena señales por fecha y descarta una fecha ajena a los precios."""
    fechas = pd.date_range("2024-01-01", periods=3)
    precios = pd.Series([100.0, 110.0, 88.0], index=fechas)
    pesos = pd.Series(
        [1.0, 0.25, 0.5, 0.9],
        index=[fechas[2], fechas[0], fechas[1], pd.Timestamp("2023-12-31")],
    )

    resultado = backtest_with_weights(precios, pesos, transaction_cost=0.0)

    assert_index_equal(resultado.index, pd.DatetimeIndex(fechas, name="Fecha"))
    comprobar_columna(resultado, OBJETIVO, [0.25, 0.5, 1.0])
    comprobar_columna(resultado, EXPOSICION, [0.0, 0.25, 0.5])
    comprobar_columna(resultado, NETO, [0.0, 0.025, -0.1])
    comprobar_columna(resultado, CAPITAL, [10000.0, 10250.0, 9225.0])


@pytest.mark.parametrize("inicio_ausente", ["fechas_omitidas", "nan_explicitos"])
def test_periodo_inicial_sin_senales_es_efectivo(inicio_ausente):
    """Las subidas anteriores a la primera señal no generan ganancias."""
    fechas = pd.date_range("2024-01-01", periods=5)
    precios = pd.Series([100.0, 200.0, 400.0, 200.0, 400.0], index=fechas)
    if inicio_ausente == "fechas_omitidas":
        pesos = pd.Series([0.5, 1.0, 1.0], index=fechas[2:])
    else:
        pesos = pd.Series([np.nan, np.nan, 0.5, 1.0, 1.0], index=fechas)

    resultado = backtest_with_weights(precios, pesos, transaction_cost=0.0)

    comprobar_columna(resultado, OBJETIVO, [0.0, 0.0, 0.5, 1.0, 1.0])
    comprobar_columna(resultado, EXPOSICION, [0.0, 0.0, 0.0, 0.5, 1.0])
    comprobar_columna(resultado, TURNOVER, [0.0, 0.0, 0.5, 2 / 3, 0.0])
    comprobar_columna(resultado, NETO, [0.0, 0.0, 0.0, -0.25, 1.0])
    comprobar_columna(resultado, CAPITAL, [10000.0, 10000.0, 10000.0, 7500.0, 15000.0])


@pytest.mark.parametrize("hueco", ["fecha_omitida", "nan_explicito"])
@pytest.mark.parametrize("posicion_hueco", [1, 3], ids=["intermedio", "final"])
@pytest.mark.parametrize("primera_senal", [0.0, 0.6], ids=["efectivo", "invertido"])
def test_hueco_despues_de_primera_senal_valida_lanza_valueerror(
    hueco, posicion_hueco, primera_senal
):
    """Rechaza huecos posteriores a una señal válida, incluso si esta es cero."""
    fechas = pd.date_range("2024-01-01", periods=4)
    precios = pd.Series(100.0, index=fechas)
    pesos = pd.Series(primera_senal, index=fechas)
    if hueco == "fecha_omitida":
        pesos = pesos.drop(fechas[posicion_hueco])
    else:
        pesos.iloc[posicion_hueco] = np.nan

    with pytest.raises(ValueError):
        backtest_with_weights(precios, pesos)


def test_todas_las_senales_nan_lanza_valueerror():
    """Sin ninguna señal válida no se puede iniciar el backtest."""
    fechas = pd.date_range("2024-01-01", periods=4)
    precios = pd.Series([100.0, 110.0, 99.0, 108.9], index=fechas)
    pesos = pd.Series(np.nan, index=fechas)

    with pytest.raises(ValueError):
        backtest_with_weights(precios, pesos)


@pytest.mark.parametrize("inicio_ausente", ["fechas_omitidas", "nan_explicitos"])
def test_primera_compra_tras_periodo_sin_senales_cobra_turnover_y_costes(
    inicio_ausente,
):
    """La compra diferida cuesta 10 euros y solo captura el retorno siguiente."""
    fechas = pd.date_range("2024-01-01", periods=4)
    precios = pd.Series([100.0, 200.0, 400.0, 440.0], index=fechas)
    if inicio_ausente == "fechas_omitidas":
        pesos = pd.Series(1.0, index=fechas[2:])
    else:
        pesos = pd.Series([np.nan, np.nan, 1.0, 1.0], index=fechas)

    resultado = backtest_with_weights(precios, pesos, transaction_cost=0.001)

    comprobar_columna(resultado, OBJETIVO, [0.0, 0.0, 1.0, 1.0])
    comprobar_columna(resultado, EXPOSICION, [0.0, 0.0, 0.0, 1.0])
    comprobar_columna(resultado, PRETRADE, [0.0, 0.0, 0.0, 1.0])
    comprobar_columna(resultado, TURNOVER, [0.0, 0.0, 1.0, 0.0])
    comprobar_columna(resultado, NETO, [0.0, 0.0, -0.001, 0.1])
    comprobar_columna(resultado, CAPITAL, [10000.0, 10000.0, 9990.0, 10989.0])
    brutos_esperados = np.array([0.0, 0.0, 0.0, 0.1])
    np.testing.assert_allclose(
        brutos_esperados - resultado[NETO].to_numpy(),
        [0.0, 0.0, 0.001, 0.0],
        atol=1e-12,
    )
