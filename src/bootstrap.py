
import math
import pandas as pd
import numpy as np

def moving_block_bootstrap(data, block_size, rng):

    N = len(data) #numero de filas del dataframe

    if block_size < 1 or block_size > N:

        raise ValueError("El tamaño del bloque no es válido")

    numero_bloques = math.ceil(N/block_size)


    bloque_lista = []

    for i in range(numero_bloques):

        inicio = rng.integers(0, N - block_size + 1)


        bloque = data.iloc[inicio:inicio + block_size]



        bloque_lista.append(bloque)



    dataframe = pd.concat(bloque_lista, ignore_index=True)

    dataframe = dataframe.iloc[: N]



    return dataframe


def annualized_sharpe(returns, trading_days=252):

    media = returns.mean()
    volatilidad = returns.std()

    return np.sqrt(trading_days) * media / volatilidad
