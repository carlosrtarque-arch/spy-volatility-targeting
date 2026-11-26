import pandas as pd

from src.strategies import calculate_pretrade_weight

def backtest_with_weights(prices, target_weights, transaction_cost=0.001, initial_capital=10000):

    retornos_spy = prices.pct_change().fillna(0)

    pesos_alineados = target_weights.reindex(prices.index)

    primera_fecha_valida = pesos_alineados.first_valid_index()

    # Comprobar que existe alguna señal válida
    if primera_fecha_valida is None:
        raise ValueError("No existe ninguna exposición válida")

    # Comprobar si hay NaN después de la primera señal válida
    if pesos_alineados.loc[primera_fecha_valida:].isna().any():
        raise ValueError("Existen valores ausentes después de la primera señal válida")

    # Los únicos NaN restantes están al principio
    pesos_alineados = pesos_alineados.fillna(0)

    exposicion_efectiva = pesos_alineados.shift(1).fillna(0)


    from src.strategies import calculate_pretrade_weight

    peso_pretrade = calculate_pretrade_weight(exposicion_efectiva, retornos_spy)

    turnover_mejor = (pesos_alineados - peso_pretrade).abs()

    costes_mejorados = transaction_cost * turnover_mejor

    retornos_estrategia_costes_mejorados = exposicion_efectiva * retornos_spy - costes_mejorados

    capital_volatility_targeting_costes_mejorados = initial_capital * (1 + retornos_estrategia_costes_mejorados).cumprod()

    resultado = pd.DataFrame(
    {
        "Rentabilidad diaria de SPY": retornos_spy,
        "Exposicion deseada al cierre": pesos_alineados,
        "Exposicion aplicada al retorno diario" : exposicion_efectiva,
        "Peso despues del movimiento del precio" : peso_pretrade,
        "Volumen relativo negociado" : turnover_mejor,
        "Rentabilidad diaria despues de costes" : retornos_estrategia_costes_mejorados,
        "Evolución del capital" : capital_volatility_targeting_costes_mejorados,
    },
    index=retornos_spy.index
)
    resultado.index.name = "Fecha"

    return resultado
