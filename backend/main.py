from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import pyodbc
import pandas as pd
from prophet import Prophet
from fastapi.encoders import jsonable_encoder


app = FastAPI()

app.add_middleware(
    
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods = ["*"],
    allow_headers=["*"]
)

#===================================#
#        CONEXION SQL SERVER        #
#===================================#
def get_connection():
    return pyodbc.connect(
        "DRIVER={SQL Server};"
        "SERVER=FELIPE\SQLEXPRESS;"
        "DATABASE=ATENTO;"
        "Trusted_Connection=yes;"
    )


def get_group_query(nivel):
    
    if nivel == "hora":
        return """
        SELECT FORMAT(fecha, 'yyyy-MM-dd HH:00') as fecha,
               AVG(tmo) as tmo,
               SUM(llamadas_recibidas) as recibidas,
               SUM(llamadas_atendidas) as atendidas
        FROM TMO_Data
        WHERE fecha BETWEEN ? AND ?
        GROUP BY FORMAT(fecha, 'yyyy-MM-dd HH:00')
        ORDER BY fecha
        """
    elif nivel == "dia":
        return """
        SELECT CAST(fecha AS DATE) as fecha,
               AVG(tmo) as tmo,
               SUM(llamadas_recibidas) as recibidas,
               SUM(llamadas_atendidas) as atendidas
        FROM tasks
        WHERE fecha BETWEEN ? AND ?
        GROUP BY CAST(fecha AS DATE)
        ORDER BY fecha
        """
    elif nivel == "mes":
        return """
        SELECT FORMAT(fecha, 'yyyy-MM') as fecha,
               AVG(tmo) as tmo,
               SUM(llamadas_recibidas) as recibidas,
               SUM(llamadas_atendidas) as atendidas
        FROM TMO_Data
        WHERE fecha BETWEEN ? AND ?
        GROUP BY FORMAT(fecha, 'yyyy-MM')
        ORDER BY fecha
        """
    elif nivel == "anio":
        return """
        SELECT YEAR(fecha) as fecha,
               AVG(tmo) as tmo,
               SUM(llamadas_recibidas) as recibidas,
               SUM(llamadas_atendidas) as atendidas
        FROM TMO_Data
        WHERE fecha BETWEEN ? AND ?
        GROUP BY YEAR(fecha)
        ORDER BY fecha
        """
        
#===================================#
#     ENDPOINT DATOS AGRUPADOS      #
#===================================#
@app.get("/datos-agrupados")
def datos_agrupados(fecha_inicio:str , fecha_fin: str, nivel:str = "dia"):
    
    conn = get_connection()
    
    df = pd.read_sql(
        get_group_query(nivel),
        conn,
        params=[fecha_inicio, fecha_fin]
    )
    
    conn.close()
    
    return df.to_dict(orient="records")

#===================================#
#                KPIS               #
#===================================#

@app.get("/kpis")
def kpis(fecha_inicio: str, fecha_fin: str):

    conn = get_connection()

    query = """
    SELECT 
        SUM(llamadas_recibidas) as total_recibidas,
        SUM(llamadas_atendidas) as total_atendidas,
        AVG(tmo) as promedio_tmo
    FROM TMO_Data
    WHERE fecha BETWEEN ? AND ?
    """

    df = pd.read_sql(query, conn, params=[fecha_inicio, fecha_fin])

    conn.close()

    total_rec = df["total_recibidas"][0] or 0
    total_ate = df["total_atendidas"][0] or 0

    porcentaje = (total_ate / total_rec * 100) if total_rec > 0 else 0

    return {
        "total_recibidas": int(total_rec),
        "total_atendidas": int(total_ate),
        "promedio_tmo": float(df["promedio_tmo"][0] or 0),
        "porcentaje_atencion": round(porcentaje, 2)
    }
#===================================#
#              PREDICT              #
#===================================#

@app.get("/prediccion")
def prediccion(
    fecha_inicio: str,
    fecha_fin: str,
    nivel: str = "mes",
    periodos: int = 30
):

    conn = get_connection()

    df = pd.read_sql("""
        SELECT fecha, tmo
        FROM TMO_Data
        WHERE fecha BETWEEN ? AND ?
        ORDER BY fecha
    """, conn, params=[fecha_inicio, fecha_fin])

    conn.close()

    df["fecha"] = pd.to_datetime(df["fecha"])

    if nivel == "dia":
        df_model = df.resample("D", on="fecha").mean().reset_index()
        freq = "D"

    elif nivel == "semana":
        df_model = df.resample("W", on="fecha").mean().reset_index()
        freq = "W"

    elif nivel == "mes":
        df_model = df.resample("ME", on="fecha").mean().reset_index()
        freq = "ME  "

    elif nivel == "anio":
        df_model = df.resample("YE", on="fecha").mean().reset_index()
        freq = "YE"

    df_model = df_model.rename(columns={"fecha": "ds", "tmo": "y"})

    ultima_fecha = df_model["ds"].max()
    
    fecha_fin_dt = pd.to_datetime(fecha_fin)
    
    if nivel == "dia":
        diff = (fecha_fin_dt - ultima_fecha).days
    elif nivel == "semana":
        diff = (fecha_fin_dt - ultima_fecha).days // 7
    elif nivel == "mes":
        diff = (fecha_fin_dt.year - ultima_fecha.year) * 12 + (fecha_fin_dt.month - ultima_fecha.month)
    elif nivel == "anio":
        diff = fecha_fin_dt.year - ultima_fecha.year
    else:
        diff = periodos
    
    periodos_final= max(diff, int(periodos), 10)
    

    model = Prophet()
    model.fit(df_model)

    #PREDICCIÓN
    future = model.make_future_dataframe(periods=periodos_final, freq=freq)
    forecast = model.predict(future)

    #REAL
    df_real = df_model[["ds", "y"]].copy()
    df_real.set_index("ds", inplace=True)

    #PRED
    df_pred = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
    df_pred.set_index("ds", inplace=True)
    
    #UNIÓN
    df_final = df_pred.join(df_real, how="left").reset_index()

    #LIMPIEZA TOTAL (IMPORTANTE)
    df_final = df_final.replace([float("inf"), float("-inf")], None)
    df_final = df_final.astype(object).where(pd.notnull(df_final), None)

    #CONVERSIÓN SEGURA A JSON
    return jsonable_encoder(df_final.to_dict(orient="records"))