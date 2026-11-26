
import pandas as pd

from src.strategies import calculate_pretrade_weight


def simulate_one_session(previous_capital, previous_close_weight, target_open_weight, overnight_return, intraday_return, transaction_cost=0.001):

    capital_apertura = previous_capital * (1 + previous_close_weight * overnight_return)

    peso_antes_de_operar = calculate_pretrade_weight(previous_close_weight, overnight_return)

    cambio_posicion = target_open_weight - peso_antes_de_operar
    turnover = abs(cambio_posicion)

    capital_post = capital_apertura * (1 - transaction_cost * turnover)

    cost = capital_apertura * transaction_cost * turnover

    capital_close = capital_post * (1 + target_open_weight * intraday_return)

    peso_close = calculate_pretrade_weight(target_open_weight, intraday_return) #a lo largo del dia el precio cambia, asi que hay que actualizar el peso de nuestro capital

    return capital_close, peso_close, turnover, cost




from src.execution import calculate_session_returns
from src.strategies import volatility_targeting


def backtest_next_open(data, target_weights, transaction_cost=0.001, initial_capital=10000):

    retornos_sesiones = calculate_session_returns(data)

    retornos_sesiones.loc[retornos_sesiones.index[0], "overnight return"] = 0.0 #el primer retorno nocturno es Nan, asi que lo convertimos a cero para evitar errores

    pesos_alineados = target_weights.reindex(data.index)

    primera_fecha_valida = pesos_alineados.first_valid_index()

    # Comprobar que existe alguna señal válida
    if primera_fecha_valida is None:
        raise ValueError("No existe ninguna exposición válida")

    # Comprobar si hay NaN después de la primera señal válida
    if pesos_alineados.loc[primera_fecha_valida:].isna().any():
        raise ValueError("Existen valores ausentes después de la primera señal válida")

    # Los únicos NaN restantes están al principio
    pesos_alineados = pesos_alineados.fillna(0)

    exposicion_apertura = pesos_alineados.shift(1).fillna(0)


    capital_actual = initial_capital
    peso_actual = 0.0

    overnight_return_lista = []
    intraday_return_lista = []
    target_open_weight_lista = []
    close_weight_lista = []
    turnover_lista = []
    cost_lista = []
    capital_lista = []

    for fecha in retornos_sesiones.index:

        retorno_nocturno = retornos_sesiones["overnight return"].loc[fecha]
        retorno_intradiario = retornos_sesiones["intraday return"].loc[fecha]
        peso_objetivo = exposicion_apertura.loc[fecha]

        capital_close, peso_close, turnover, cost = simulate_one_session(
            previous_capital=capital_actual,
            previous_close_weight=peso_actual,
            target_open_weight=peso_objetivo,
            overnight_return=retorno_nocturno,
            intraday_return=retorno_intradiario,
            transaction_cost=transaction_cost
        )



        # Guardar resultados


        overnight_return_lista.append(retorno_nocturno)
        intraday_return_lista.append(retorno_intradiario)
        target_open_weight_lista.append(peso_objetivo)
        close_weight_lista.append(peso_close)
        turnover_lista.append(turnover)
        cost_lista.append(cost)
        capital_lista.append(capital_close)



        capital_actual = capital_close
        peso_actual = peso_close


    resultado = pd.DataFrame({"Retorno nocturno de SPY":overnight_return_lista,
                                       "Retorno intradiario de SPY":intraday_return_lista,
                                       "Exposicion objetivo de la apertura":target_open_weight_lista,
                                         "Exposicion real al cierre":close_weight_lista,
                                           "Volumen relativo negociado":turnover_lista,
                                            "Coste monetario de las operaciones":cost_lista,
                                             "Patrimonio al cierre":capital_lista, },
                                             index= retornos_sesiones.index)

    resultado.index.name = "Fecha"

    resultado["Retorno neto"] = (resultado["Patrimonio al cierre"]/ resultado["Patrimonio al cierre"].shift(1).fillna(initial_capital)- 1)

    return resultado
