
import pandas as pd

def calculate_session_returns(data):

    factor_ajuste = data["Adj Close"] / data["Close"]

    open_ajustado = data["Open"] * factor_ajuste
    close_ajustado = data["Adj Close"]

    overnight_return = (open_ajustado/close_ajustado.shift(1)) - 1
    intraday_return = (close_ajustado/open_ajustado) - 1

    daily_return = data["Adj Close"].pct_change()

    daily_return2 = (1 + overnight_return) * (1 + intraday_return) - 1

    dataframe = pd.DataFrame({"overnight return": overnight_return, "intraday return": intraday_return, "daily return": daily_return, "daily return2": daily_return2  })

    return dataframe
