# Objetivo: crear una función reutilizable que descargue precios históricos de un activo
# financiero y devuelva un DataFrame correctamente estructurado.


import yfinance as yf

def download_market_data(ticker, start, end):


    datos = yf.download(
    ticker,
    start=start,
    end=end,
    interval="1d",
    auto_adjust=False,
    multi_level_index=False)

    if datos.empty == True:

        raise ValueError("No se han descargado datos")


    datos = datos.sort_index()

    return datos
