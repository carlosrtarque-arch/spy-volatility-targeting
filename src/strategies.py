import numpy as np

def volatility_targeting(volatility, target_vol=0.15):

    #w = (target_vol/volatility).clip(lower =0, upper = 1) #porcentaje de capital expuesto
    w = np.clip(target_vol / volatility, 0, 1)

    return w


def strategy_performance_metrics(returns, capital, initial_capital=10000):

    rentabilidad_acumulada = (1 + returns).prod() - 1

    volatilidad_retornos = returns.std()

    volatilidad_anualizada = volatilidad_retornos * np.sqrt(252)

    Rf = 0 #rentabilidad libre de riesgos, por ahora vale cero
    rentabilidad_media = returns.mean()

    sharpe_ratio_anualizado = (rentabilidad_media - Rf)* np.sqrt(252)/volatilidad_retornos


    maximos = np.maximum.accumulate(
        np.maximum(capital, initial_capital)

    )

    drawdowns = (capital - maximos)/maximos

    maximum_drawdown = np.min(drawdowns)

    return rentabilidad_acumulada, volatilidad_anualizada, sharpe_ratio_anualizado, maximum_drawdown



def calculate_pretrade_weight(previous_weight, asset_return):

    w_pretrade = (
        previous_weight * (1 + asset_return)
        / (1 + previous_weight * asset_return)
    )

    return w_pretrade


# def calculate_pretrade_weight(previous_weight, asset_return):

#     peso_anterior = previous_weight.iloc[0]

#     w_antesdelaoperacion_lista = []

#     for j in asset_return:

#         w_antesdelaoperacion = (peso_anterior * (1 + j)) / (1 + peso_anterior * j)

#         w_antesdelaoperacion_lista.append(w_antesdelaoperacion)

#         peso_anterior = w_antesdelaoperacion

#     return w_antesdelaoperacion_lista
