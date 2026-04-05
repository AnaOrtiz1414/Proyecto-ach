# ==============================================
# 07_modelo_sarimax.py
# SARIMAX por entidad con corte21 como exógena
# ==============================================

import os
import warnings
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from neo4j import GraphDatabase
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX
pd.set_option("display.float_format", "{:,.2f}".format)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 220)

warnings.filterwarnings("ignore")

DB_NAME = "achdb"
TEST_START = pd.Timestamp("2024-01-01")
MIN_TRAIN_POINTS = 18

load_dotenv()

driver = GraphDatabase.driver(
    os.getenv("NEO4J_URI"),
    auth=(os.getenv("NEO4J_USER"), os.getenv("NEO4J_PASSWORD"))
)

Q_RESUMEN = """
MATCH (e:Entidad)-[:TIENE_CIERRE_MENSUAL]->(c:CierreMensualEntidad)-[:EN_PERIODO]->(p:Periodo)
RETURN
    toString(e.codEF) AS cod_ef,
    toString(p.id) AS periodo,
    toFloat(c.corte21) AS corte21,
    toFloat(c.cierre_mes) AS cierre_mes,
    toFloat(c.delta) AS delta,
    coalesce(c.tiene_prefactura, false) AS tiene_prefactura,
    coalesce(c.tiene_cierre, false) AS tiene_cierre
ORDER BY cod_ef, periodo
"""

def print_block(title: str):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

def read_summary() -> pd.DataFrame:
    with driver.session(database=DB_NAME) as session:
        df = pd.DataFrame(session.run(Q_RESUMEN).data())

    if df.empty:
        raise ValueError("No se encontraron datos en Neo4j.")

    df["cod_ef"] = df["cod_ef"].astype(str).str.strip()
    df["periodo_dt"] = pd.to_datetime(df["periodo"] + "-01", errors="coerce")
    df["corte21"] = pd.to_numeric(df["corte21"], errors="coerce")
    df["cierre_mes"] = pd.to_numeric(df["cierre_mes"], errors="coerce")
    df["delta"] = pd.to_numeric(df["delta"], errors="coerce")
    df["tiene_prefactura"] = df["tiene_prefactura"].fillna(False).astype(bool)
    df["tiene_cierre"] = df["tiene_cierre"].fillna(False).astype(bool)

    return df.sort_values(["cod_ef", "periodo_dt"]).reset_index(drop=True)

def fit_sarimax_entity(train: pd.DataFrame):
    model = SARIMAX(
        endog=train["cierre_mes"],
        exog=train[["corte21"]],
        order=(1, 1, 1),
        seasonal_order=(0, 1, 1, 12),
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    return model.fit(disp=False)

def main():
    print_block("1. LECTURA DESDE NEO4J")
    df = read_summary()
    observed = df[df["tiene_prefactura"] & df["tiene_cierre"]].copy()
    future = df[df["tiene_prefactura"] & ~df["tiene_cierre"]].copy()

    print("Total observadas:", len(observed))
    print("Total futuras:", len(future))
    print("Entidades observadas:", observed["cod_ef"].nunique())

    test_rows = []
    future_rows = []

    print_block("2. ENTRENAMIENTO POR ENTIDAD")
    for cod_ef, grp in observed.groupby("cod_ef"):
        grp = grp.sort_values("periodo_dt").copy()

        train = grp[grp["periodo_dt"] < TEST_START].copy()
        test = grp[grp["periodo_dt"] >= TEST_START].copy()

        if len(train) < MIN_TRAIN_POINTS or test.empty:
            continue

        try:
            fit = fit_sarimax_entity(train)

            pred_test = fit.get_forecast(
                steps=len(test),
                exog=test[["corte21"]]
            ).predicted_mean

            test_local = test.copy()
            test_local["cierre_pred"] = np.maximum(pred_test.values, test_local["corte21"].values)
            test_local["delta_pred"] = test_local["cierre_pred"] - test_local["corte21"]
            test_local["error_cierre"] = test_local["cierre_pred"] - test_local["cierre_mes"]
            test_local["ape_cierre"] = np.abs(test_local["error_cierre"] / test_local["cierre_mes"]) * 100
            test_rows.append(test_local)

            future_ent = future[future["cod_ef"] == cod_ef].sort_values("periodo_dt").copy()
            if not future_ent.empty:
                pred_future = fit.get_forecast(
                    steps=len(future_ent),
                    exog=future_ent[["corte21"]]
                ).predicted_mean

                future_ent["cierre_pred"] = np.maximum(pred_future.values, future_ent["corte21"].values)
                future_ent["delta_pred"] = future_ent["cierre_pred"] - future_ent["corte21"]
                future_ent["modelo"] = "SARIMAX"
                future_rows.append(future_ent)

        except Exception as e:
            print(f"Entidad {cod_ef} falló en SARIMAX: {e}")

    if not test_rows:
        raise ValueError("No se pudieron generar predicciones test con SARIMAX.")

    test_pred = pd.concat(test_rows, ignore_index=True).sort_values(["cod_ef", "periodo_dt"])
    test_pred["delta"] = test_pred["delta"].astype(float)

    print_block("3. MÉTRICAS TEST")
    rmse_delta = rmse(test_pred["delta"], test_pred["delta_pred"])
    mae_delta = mean_absolute_error(test_pred["delta"], test_pred["delta_pred"])
    rmse_cierre = rmse(test_pred["cierre_mes"], test_pred["cierre_pred"])
    mae_cierre = mean_absolute_error(test_pred["cierre_mes"], test_pred["cierre_pred"])
    mape_cierre = test_pred["ape_cierre"].replace([np.inf, -np.inf], np.nan).dropna().mean()

    print(f"RMSE delta:  {rmse_delta:,.2f}")
    print(f"MAE delta:   {mae_delta:,.2f}")
    print(f"RMSE cierre: {rmse_cierre:,.2f}")
    print(f"MAE cierre:  {mae_cierre:,.2f}")
    print(f"MAPE cierre: {mape_cierre:,.2f}%")

    print("\nPrimeras 15 predicciones test:")
    print(
        test_pred[
            ["cod_ef", "periodo", "corte21", "cierre_mes", "delta", "delta_pred", "cierre_pred", "error_cierre"]
        ].head(15).to_string(index=False)
    )

    print_block("4. RESUMEN POR ENTIDAD")
    resumen = (
        test_pred.groupby("cod_ef")
        .agg(
            n=("cod_ef", "count"),
            mae_cierre=("error_cierre", lambda s: np.abs(s).mean()),
            mape_cierre=("ape_cierre", "mean")
        )
        .reset_index()
        .sort_values("mae_cierre", ascending=False)
    )
    print(resumen.head(15).to_string(index=False))

    print_block("5. PREDICCIÓN FUTURA")
    if future_rows:
        future_pred = pd.concat(future_rows, ignore_index=True).sort_values(["cod_ef", "periodo_dt"])
        print("Filas futuras:", len(future_pred))
        print(future_pred[["cod_ef", "periodo", "corte21", "delta_pred", "cierre_pred"]].head(15).to_string(index=False))
    else:
        print("No se generaron predicciones futuras con SARIMAX.")

if __name__ == "__main__":
    try:
        main()
    finally:
        driver.close()