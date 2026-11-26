"""Pruebas con precios y señales sintéticos para la ejecución en apertura.

Los esperados proceden de posiciones y patrimonios calculados a mano, sin
utilizar las funciones del motor como oráculo. La señal del cierre t se
ejecuta en la apertura t+1. El modelo cobra c * turnover * capital_apertura
y aplica el peso objetivo al patrimonio restante antes del tramo intradiario.
No se presupone una liquidación al terminar el periodo.
"""

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_index_equal, assert_series_equal

from src.backtest_open import backtest_next_open, simulate_one_session
from src.execution import calculate_session_returns
from src.strategies import calculate_pretrade_weight


NOCTURNO = "Retorno nocturno de SPY"
INTRADIARIO = "Retorno intradiario de SPY"
OBJETIVO = "Exposicion objetivo de la apertura"
CIERRE = "Exposicion real al cierre"
TURNOVER = "Volumen relativo negociado"
COSTE = "Coste monetario de las operaciones"
CAPITAL = "Patrimonio al cierre"
NETO = "Retorno neto"


def datos_sinteticos(aperturas, cierres, ajustados=None):
    """Solo las columnas de precios utilizadas por el motor; ninguna descarga."""
    return pd.DataFrame(
        {
            "Open": aperturas,
            "Close": cierres,
            "Adj Close": cierres if ajustados is None else ajustados,
        },
        index=pd.date_range("2024-01-01", periods=len(aperturas)),
        dtype=float,
    )


def comprobar_columna(resultado, columna, valores):
    esperado = pd.Series(valores, index=resultado.index, name=columna, dtype=float)
    assert_series_equal(resultado[columna], esperado, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("coste", [0.0, 0.001, 0.01])
def test_cartera_en_efectivo_con_gaps_y_movimientos_intradiarios(coste):
    datos = datos_sinteticos([100, 200, 50, 160], [120, 100, 80, 40])
    pesos = pd.Series(0.0, index=datos.index)

    resultado = backtest_next_open(
        datos, pesos, transaction_cost=coste, initial_capital=1000
    )

    for columna in (OBJETIVO, CIERRE, TURNOVER, COSTE, NETO):
        comprobar_columna(resultado, columna, [0.0] * 4)
    comprobar_columna(resultado, CAPITAL, [1000.0] * 4)
    assert not resultado.isna().any().any()


def test_inversion_total_replica_activo_desde_la_primera_apertura_ejecutada():
    datos = datos_sinteticos([100, 120, 145.2, 139.392], [100, 132, 116.16, 153.3312])
    pesos = pd.Series(1.0, index=datos.index)

    resultado = backtest_next_open(
        datos, pesos, transaction_cost=0, initial_capital=1000
    )

    # El gap inicial +20 % sucede antes de comprar; solo se captura el +10 %
    # intradiario. Después: 1.1 * 0.8 = 0.88 y 1.2 * 1.1 = 1.32.
    comprobar_columna(resultado, OBJETIVO, [0, 1, 1, 1])
    comprobar_columna(resultado, CIERRE, [0, 1, 1, 1])
    comprobar_columna(resultado, TURNOVER, [0, 1, 0, 0])
    comprobar_columna(resultado, COSTE, [0, 0, 0, 0])
    comprobar_columna(resultado, NETO, [0, 0.1, -0.12, 0.32])
    comprobar_columna(resultado, CAPITAL, [1000, 1100, 968, 1277.76])
    np.testing.assert_allclose(
        resultado[NETO].iloc[2:], datos["Adj Close"].pct_change().iloc[2:],
        rtol=1e-12, atol=1e-12,
    )


def test_senal_al_cierre_compra_y_vende_solo_en_la_apertura_siguiente():
    datos = datos_sinteticos([100, 200, 800, 800], [100, 400, 400, 1600])
    pesos = pd.Series([0.0, 1.0, 0.0, 1.0], index=datos.index)

    resultado = backtest_next_open(
        datos, pesos, transaction_cost=0, initial_capital=1000
    )

    # La compra pierde el gap 400 -> 800 y sufre el intradía 800 -> 400.
    # La venta siguiente captura el gap 400 -> 800, pero no 800 -> 1600.
    comprobar_columna(resultado, NOCTURNO, [0, 1, 1, 1])
    comprobar_columna(resultado, INTRADIARIO, [0, 1, -0.5, 1])
    comprobar_columna(resultado, OBJETIVO, [0, 0, 1, 0])
    comprobar_columna(resultado, CIERRE, [0, 0, 1, 0])
    comprobar_columna(resultado, TURNOVER, [0, 0, 1, 1])
    comprobar_columna(resultado, NETO, [0, 0, -0.5, 1])
    comprobar_columna(resultado, CAPITAL, [1000, 1000, 500, 1000])


def test_senales_futuras_no_modifican_la_sesion_actual_ni_las_anteriores():
    datos = datos_sinteticos([100, 110, 90, 120, 80], [105, 100, 99, 108, 88])
    pesos = pd.Series(0.5, index=datos.index)
    alternativos = pesos.copy()
    alternativos.iloc[2:] = [0.0, 1.0, 0.0]

    original = backtest_next_open(datos, pesos)
    alternativo = backtest_next_open(datos, alternativos)

    assert_frame_equal(original.iloc[:3], alternativo.iloc[:3])
    assert original[OBJETIVO].iloc[3] == pytest.approx(0.5)
    assert alternativo[OBJETIVO].iloc[3] == pytest.approx(0.0)
    assert original[CAPITAL].iloc[3] != pytest.approx(alternativo[CAPITAL].iloc[3])


@pytest.mark.parametrize(
    "peso,retorno,esperado,capital_apertura",
    [
        (0.0, 0.2, 0.0, 1000.0),
        (1.0, -0.2, 1.0, 800.0),
        (0.5, 0.2, 6 / 11, 1100.0),
        (0.5, -0.2, 4 / 9, 900.0),
        (0.5, 0.0, 0.5, 1000.0),
    ],
    ids=["efectivo", "total_caida", "parcial_subida", "parcial_caida", "plano"],
)
def test_peso_nocturno_es_valor_del_activo_sobre_patrimonio_de_apertura(
    peso, retorno, esperado, capital_apertura
):
    # Con 500 en activo y 500 en efectivo: 600/1100 o 400/900.
    assert calculate_pretrade_weight(peso, retorno) == pytest.approx(esperado)

    resultado = simulate_one_session(
        previous_capital=1000,
        previous_close_weight=peso,
        target_open_weight=esperado,
        overnight_return=retorno,
        intraday_return=0,
        transaction_cost=0.01,
    )

    # Fijar como objetivo el peso que ya existe evita toda operación.
    assert resultado == pytest.approx((capital_apertura, esperado, 0, 0))


@pytest.mark.parametrize("tasa", [0.0, 0.001, 0.01])
@pytest.mark.parametrize(
    "peso_previo,gap,objetivo,intradia,apertura,turnover,peso_cierre",
    [
        (0.0, 0.2, 1.0, 0.1, 1000, 1.0, 1.0),
        (0.5, 0.2, 0.8, 0.1, 1100, 14 / 55, 22 / 27),
        (0.5, 0.2, 0.2, -0.1, 1100, 19 / 55, 9 / 49),
        (0.5, -0.2, 0.0, 0.5, 900, 4 / 9, 0.0),
    ],
    ids=["compra_inicial", "aumentar_posicion", "venta_parcial", "liquidacion"],
)
def test_turnover_y_coste_de_compras_y_ventas_antes_del_intradia(
    tasa, peso_previo, gap, objetivo, intradia, apertura, turnover, peso_cierre
):
    resultado = simulate_one_session(
        previous_capital=1000,
        previous_close_weight=peso_previo,
        target_open_weight=objetivo,
        overnight_return=gap,
        intraday_return=intradia,
        transaction_cost=tasa,
    )

    # Compra parcial: 0.8 - 600/1100 = 14/55; venta: 600/1100 - 0.2
    # = 19/55. Con tasa 1 %, los costes son 2.8 y 3.8, respectivamente.
    coste = apertura * tasa * turnover
    capital = (apertura - coste) * (1 + objetivo * intradia)
    assert resultado == pytest.approx((capital, peso_cierre, turnover, coste))


def test_peso_real_del_cierre_se_utiliza_en_la_siguiente_noche_y_operacion():
    datos = datos_sinteticos([100, 100, 144], [100, 120, 129.6])
    pesos = pd.Series(0.5, index=datos.index)

    resultado = backtest_next_open(
        datos, pesos, transaction_cost=0, initial_capital=1000
    )

    # Primera compra: 500 en activo y 500 en efectivo. Al cierre, 600/1100.
    # Noche siguiente: activo 720, efectivo 500, patrimonio 1220.
    # Vender hasta 50 % supone 720/1220 - 1/2 = 11/122 de turnover.
    # Al cierre: activo 610 * 0.9 = 549, efectivo 610, peso 549/1159.
    comprobar_columna(resultado, OBJETIVO, [0, 0.5, 0.5])
    comprobar_columna(resultado, CIERRE, [0, 6 / 11, 9 / 19])
    comprobar_columna(resultado, TURNOVER, [0, 0.5, 11 / 122])
    comprobar_columna(resultado, CAPITAL, [1000, 1100, 1159])
    comprobar_columna(resultado, NETO, [0, 0.1, 59 / 1100])


@pytest.mark.parametrize("capital_inicial", [1000.0, 2500.0])
def test_capitalizacion_compuesta_y_neto_incluyen_costes_de_compra_y_venta(
    capital_inicial,
):
    datos = datos_sinteticos([100, 120, 145.2, 139.392], [100, 132, 116.16, 69.696])
    pesos = pd.Series([1.0, 1.0, 0.0, 0.0], index=datos.index)

    resultado = backtest_next_open(
        datos, pesos, transaction_cost=0.01, initial_capital=capital_inicial
    )

    # Factores: 1; compra 0.99 * intradía 1.1; noche 1.1 * intradía
    # 0.8; noche 1.2 * venta 0.99 (el intradía -50 % ya no se captura).
    netos = np.array([0, 0.089, -0.12, 0.188])
    comprobar_columna(resultado, NETO, netos)
    comprobar_columna(
        resultado, CAPITAL,
        capital_inicial * np.array([1, 1.089, 0.95832, 1.13848416]),
    )
    comprobar_columna(resultado, TURNOVER, [0, 1, 0, 1])
    comprobar_columna(
        resultado, COSTE, capital_inicial * np.array([0, 0.01, 0, 0.01149984])
    )
    np.testing.assert_allclose(
        resultado[CAPITAL], capital_inicial * np.cumprod(1 + netos),
        rtol=1e-12, atol=1e-12,
    )


@pytest.mark.parametrize("tasa", [0.0, 0.01])
@pytest.mark.parametrize("ausentes", ["nan_explicitos", "fechas_omitidas"])
def test_ausentes_iniciales_son_efectivo_y_primera_compra_se_retrasa(tasa, ausentes):
    datos = datos_sinteticos([100, 200, 400, 800, 400], [200, 400, 800, 400, 800])
    if ausentes == "nan_explicitos":
        pesos = pd.Series([np.nan, np.nan, 1.0, 1.0, 1.0], index=datos.index)
    else:
        pesos = pd.Series(1.0, index=datos.index[2:])

    resultado = backtest_next_open(
        datos, pesos, transaction_cost=tasa, initial_capital=1000
    )

    comprobar_columna(resultado, OBJETIVO, [0, 0, 0, 1, 1])
    comprobar_columna(resultado, CIERRE, [0, 0, 0, 1, 1])
    comprobar_columna(resultado, TURNOVER, [0, 0, 0, 1, 0])
    comprobar_columna(resultado, COSTE, [0, 0, 0, 1000 * tasa, 0])
    comprobar_columna(
        resultado, CAPITAL, [1000, 1000, 1000, 500 * (1 - tasa), 1000 * (1 - tasa)]
    )
    comprobar_columna(resultado, NETO, [0, 0, 0, 0.5 * (1 - tasa) - 1, 1])
    assert not resultado.isna().any().any()


@pytest.mark.parametrize("ausente", ["nan_explicito", "fecha_omitida"])
@pytest.mark.parametrize("posicion", [1, 3], ids=["intermedio", "ultima_senal"])
@pytest.mark.parametrize("primera_senal", [0.0, 0.5], ids=["efectivo", "invertido"])
def test_ausentes_tras_primera_senal_valida_se_rechazan(
    ausente, posicion, primera_senal
):
    datos = datos_sinteticos([100] * 4, [100] * 4)
    pesos = pd.Series(primera_senal, index=datos.index)
    if ausente == "fecha_omitida":
        pesos = pesos.drop(datos.index[posicion])
    else:
        pesos.iloc[posicion] = np.nan

    # También se exige la última señal, aunque su ejecución quede fuera del
    # periodo. Se documenta esta validación estricta del contrato actual.
    with pytest.raises(ValueError, match="Existen valores ausentes"):
        backtest_next_open(datos, pesos)


@pytest.mark.parametrize("caso", ["todos_nan", "serie_vacia", "fechas_ajenas"])
def test_sin_senal_valida_alineada_se_rechaza(caso):
    datos = datos_sinteticos([100, 110, 90], [105, 100, 99])
    if caso == "todos_nan":
        pesos = pd.Series(np.nan, index=datos.index)
    elif caso == "serie_vacia":
        pesos = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    else:
        pesos = pd.Series([1.0], index=[pd.Timestamp("2023-12-31")])

    with pytest.raises(ValueError, match="No existe ninguna"):
        backtest_next_open(datos, pesos)


@pytest.mark.parametrize("sesiones", [1, 3])
def test_primera_senal_en_ultima_fecha_no_se_ejecuta(sesiones):
    datos = datos_sinteticos([100] * sesiones, [200] * sesiones)
    pesos = pd.Series([1.0], index=datos.index[-1:])

    resultado = backtest_next_open(
        datos, pesos, transaction_cost=0.01, initial_capital=1000
    )

    for columna in (OBJETIVO, CIERRE, TURNOVER, COSTE, NETO):
        comprobar_columna(resultado, columna, [0.0] * sesiones)
    comprobar_columna(resultado, CAPITAL, [1000.0] * sesiones)


def test_senales_se_alinean_por_fecha_antes_de_retrasarse_una_sesion():
    datos = datos_sinteticos([100, 100, 110], [100, 110, 88])
    fechas = datos.index.copy()
    pesos = pd.Series(
        [1.0, 0.25, 0.5, 0.9],
        index=[fechas[2], fechas[0], fechas[1], pd.Timestamp("2023-12-31")],
    )

    resultado = backtest_next_open(
        datos, pesos, transaction_cost=0, initial_capital=1000
    )

    assert_index_equal(resultado.index, pd.DatetimeIndex(fechas, name="Fecha"))
    comprobar_columna(resultado, OBJETIVO, [0, 0.25, 0.5])
    comprobar_columna(resultado, CIERRE, [0, 11 / 41, 4 / 9])
    comprobar_columna(resultado, TURNOVER, [0, 0.25, 19 / 82])
    comprobar_columna(resultado, NETO, [0, 0.025, -0.1])
    comprobar_columna(resultado, CAPITAL, [1000, 1025, 922.5])


@pytest.fixture
def datos_con_ajustes_variables():
    # Factores de ajuste 0.5, 1, 0.5, 1; aperturas ajustadas 100, 110, 99, 120.
    return datos_sinteticos([200, 110, 198, 120], [200, 120, 180, 150], [100, 120, 90, 150])


def test_identidad_retornos_nocturnos_intradiarios_y_diarios_ajustados(
    datos_con_ajustes_variables,
):
    datos = datos_con_ajustes_variables

    retornos = calculate_session_returns(datos)

    comprobar_columna(retornos, "overnight return", [np.nan, 0.1, -0.175, 1 / 3])
    comprobar_columna(retornos, "intraday return", [0, 1 / 11, -1 / 11, 0.25])
    for columna in ("daily return", "daily return2"):
        comprobar_columna(retornos, columna, [np.nan, 0.2, -0.25, 2 / 3])
    np.testing.assert_allclose(
        (1 + retornos["overnight return"].iloc[1:])
        * (1 + retornos["intraday return"].iloc[1:]),
        1 + retornos["daily return"].iloc[1:], rtol=1e-12, atol=1e-12,
    )

    pesos = pd.Series(0.0, index=datos.index)
    resultado = backtest_next_open(datos, pesos)
    # Solo el backtester convierte en cero el nocturno desconocido inicial.
    comprobar_columna(resultado, NOCTURNO, [0, 0.1, -0.175, 1 / 3])
    comprobar_columna(resultado, INTRADIARIO, [0, 1 / 11, -1 / 11, 0.25])


@pytest.mark.parametrize("tasa", [0.0, 0.01])
def test_buy_and_hold_ajustado_sin_operaciones_tras_la_compra_inicial(
    datos_con_ajustes_variables, tasa
):
    datos = datos_con_ajustes_variables
    pesos = pd.Series(1.0, index=datos.index)

    resultado = backtest_next_open(
        datos, pesos, transaction_cost=tasa, initial_capital=1000
    )

    # Comprar en apertura ajustada 110: unidades = (1000 - coste) / 110.
    # Mantener esas unidades, valoradas a cierres ajustados 120, 90 y 150.
    comprobar_columna(
        resultado, CAPITAL,
        [1000, (1 - tasa) * 12000 / 11, (1 - tasa) * 9000 / 11,
         (1 - tasa) * 15000 / 11],
    )
    comprobar_columna(resultado, NETO, [0, (1 - tasa) * 12 / 11 - 1, -0.25, 2 / 3])
    comprobar_columna(resultado, TURNOVER, [0, 1, 0, 0])
    comprobar_columna(resultado, COSTE, [0, 1000 * tasa, 0, 0])
    comprobar_columna(resultado, CIERRE, [0, 1, 1, 1])


def test_buy_and_hold_parcial_con_efectivo_y_pesos_que_derivan():
    datos = datos_sinteticos([100, 100, 120, 90], [100, 120, 90, 150])
    # Objetivos coincidentes con la posición existente: cinco unidades del
    # activo y 500 en efectivo. No se restaura un peso constante del 50 %.
    pesos = pd.Series([0.5, 6 / 11, 9 / 19, 0.0], index=datos.index)

    resultado = backtest_next_open(
        datos, pesos, transaction_cost=0, initial_capital=1000
    )

    comprobar_columna(resultado, CAPITAL, [1000, 1100, 950, 1250])
    comprobar_columna(resultado, CIERRE, [0, 6 / 11, 9 / 19, 0.6])
    comprobar_columna(resultado, TURNOVER, [0, 0.5, 0, 0])
    comprobar_columna(resultado, COSTE, [0, 0, 0, 0])
    comprobar_columna(resultado, NETO, [0, 0.1, -3 / 22, 6 / 19])
