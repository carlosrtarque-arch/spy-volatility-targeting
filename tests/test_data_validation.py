import pandas as pd
import pytest

from src.data_validation import validate_market_data


@pytest.fixture
def datos_validos():
    """Tres sesiones sintéticas con precios positivos y volumen."""
    return pd.DataFrame(
        {
            "Open": [100.0, 101.0, 102.0],
            "High": [102.0, 103.0, 104.0],
            "Low": [99.0, 100.0, 101.0],
            "Close": [101.0, 102.0, 103.0],
            "Adj Close": [101.0, 102.0, 103.0],
            "Volume": [1000, 1100, 1200],
        },
        index=pd.date_range("2024-01-01", periods=3, freq="D"),
    )


def test_datos_validos(datos_validos):
    """Los datos válidos devuelven todos los indicadores sin incidencias."""
    assert validate_market_data(datos_validos) == {
        "valores_ausentes": dict.fromkeys(datos_validos.columns, 0),
        "fechas_duplicadas": 0,
        "orden_cronologico": True,
        "precios_no_positivos": False,
    }


def test_valores_ausentes(datos_validos):
    """Cuenta los valores ausentes por columna, incluidos precio y volumen."""
    datos_validos.loc[datos_validos.index[:2], "Close"] = float("nan")
    datos_validos.loc[datos_validos.index[2], "Volume"] = float("nan")

    resultado = validate_market_data(datos_validos)

    esperados = dict.fromkeys(datos_validos.columns, 0)
    esperados.update({"Close": 2, "Volume": 1})
    assert resultado["valores_ausentes"] == esperados
    assert resultado["precios_no_positivos"] is False


def test_fechas_duplicadas(datos_validos):
    """Cuenta las repeticiones de fecha aunque el índice siga ordenado."""
    datos_validos.index = pd.to_datetime(["2024-01-01"] * 3)

    resultado = validate_market_data(datos_validos)

    assert resultado["fechas_duplicadas"] == 2
    assert resultado["orden_cronologico"] is True


def test_fechas_desordenadas(datos_validos):
    """Detecta sesiones fuera de orden sin confundirlas con duplicados."""
    datos = datos_validos.iloc[[0, 2, 1]]

    resultado = validate_market_data(datos)

    assert resultado["orden_cronologico"] is False
    assert resultado["fechas_duplicadas"] == 0


@pytest.mark.parametrize("columna", ["Open", "High", "Low", "Close", "Adj Close"])
@pytest.mark.parametrize("precio", [0.0, -1.0], ids=["cero", "negativo"])
def test_precios_no_positivos(datos_validos, columna, precio):
    """Detecta tanto cero como precios negativos en cada columna de precios."""
    datos_validos.loc[datos_validos.index[1], columna] = precio

    resultado = validate_market_data(datos_validos)

    assert resultado["precios_no_positivos"] is True
