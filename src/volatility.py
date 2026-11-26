
import numpy as np
import pandas as pd

def calculate_rolling_volatility(prices, window=20, trading_days=252):


    retornos_diarios = prices.pct_change()

    volatilidad_movil = ((retornos_diarios.rolling(window)).std())

    volatilidad_movil_anualizada = np.sqrt(trading_days) * volatilidad_movil

    return volatilidad_movil_anualizada


def calculate_forward_volatility(prices, window=20, trading_days=252):

    retornos_diarios = prices.pct_change()

    volatilidad_movil = ((retornos_diarios.rolling(window)).std())

    volatilidad_movil_anualizada = np.sqrt(trading_days) * volatilidad_movil

    volatilidad_movil_futura = volatilidad_movil_anualizada.shift(-window)



    return volatilidad_movil_futura


def calculate_ewma_volatility(prices, lambda_=0.94, trading_days=252):

    retornos_diarios = prices.pct_change()

    varianza_inicial = retornos_diarios.iloc[1:21].var()

    varianza = varianza_inicial

    volatilidad_anualizada = np.sqrt(varianza)* np.sqrt(trading_days)

    volatilidad_lista = [volatilidad_anualizada]

    for retorno in retornos_diarios.iloc[21:]:

        varianza = (lambda_*varianza + (1-lambda_)*retorno**2)

        volatilidad_anualizada = np.sqrt(varianza)* np.sqrt(trading_days)

        volatilidad_lista.append(volatilidad_anualizada)


    fechas = retornos_diarios.index[20:]
    volatilidad = pd.DataFrame({
    'Volatilidad_EWMA': volatilidad_lista
}, index=fechas)


    return volatilidad
