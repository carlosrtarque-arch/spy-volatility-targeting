




def validate_market_data(datos):

    valores_ausentes = datos.isna().sum().to_dict()            # Valores ausentes por columna
    fechas_duplicadas = int(datos.index.duplicated().sum()) # Fechas duplicadas
    ordenacion_cronologica = datos.index.is_monotonic_increasing # Orden cronológico

    columnas_precios = ["Open", "High", "Low", "Close", "Adj Close"]

    precios = datos[columnas_precios]

    precios_no_positivos = bool((precios <=0).any().any())



    diccionario = {
    "valores_ausentes": valores_ausentes,
    "fechas_duplicadas": fechas_duplicadas,
    "orden_cronologico": ordenacion_cronologica,
    "precios_no_positivos": precios_no_positivos
}

    return diccionario
