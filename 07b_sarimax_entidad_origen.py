# ==============================================
# 07b_sarimax_entidad_origen.py
# SARIMAX por serie
# Nivel: Entidad + Origen + Periodo
# Versión robusta contra explosión numérica
# ==============================================

import os
import warnings
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from neo4j import GraphDatabase
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

pd.set_option("display.float_format", "{:,.2f}".format)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 260)

DB_NAME = "achdb"
TEST_START = pd.Timestamp("2024-01-01")
MIN_TRAIN_POINTS = 18

# Umbrales de seguridad
MAX_ABS_PRED = 1e9
MAX_RATIO_PRED_VS_REAL = 50

load_dotenv()

driver = GraphDatabase.driver(
    os.getenv("NEO4J_URI"),
    auth=(os.getenv("NEO4J_USER"), os.getenv("NEO4J_PASSWORD"))
)

Q_ORIGEN = """
MATCH (e:Entidad)-[:TIENE_DETALLE_CIERRE]->(d:CierreMensualDetalle)-[:EN_PERIODO]->(p:Periodo)
MATCH (d)-[:POR_ORIGEN]->(o:Origen)
WITH e, p, o,
     sum(CASE WHEN d.tipo_corte = 'corte21' THEN d.cantidad ELSE 0 END) AS corte21_sum,
     sum(CASE WHEN d.tipo_corte = 'cierre' THEN d.cantidad ELSE 0 END) AS cierre_sum,
     sum(CASE WHEN d.tipo_corte = 'corte21' THEN 1 ELSE 0 END) AS n_pref,
     sum(CASE WHEN d.tipo_corte = 'cierre' THEN 1 ELSE 0 END) AS n_cierre
RETURN
    toString(e.codEF) AS cod_ef,
    toString(o.nombre) AS origen,
    toString(p.id) AS periodo,
    CASE WHEN n_pref = 0 THEN NULL ELSE toFloat(corte21_sum) END AS corte21,
    CASE WHEN n_cierre = 0 THEN NULL ELSE toFloat(cierre_sum) END AS cierre_mes,
    CASE
        WHEN n_pref > 0 AND n_cierre > 0 THEN toFloat(cierre_sum - corte21_sum)
        ELSE NULL
    END AS delta,
    (n_pref > 0) AS tiene_prefactura,
    (n_cierre > 0) AS tiene_cierre
ORDER BY cod_ef, origen, periodo
"""

def print_block(title: str):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

def wmape(y_true, y_pred):
    denom = np.sum(np.abs(y_true))
    if denom == 0:
        return np.nan
    return np.sum(np.abs(y_true - y_pred)) / denom

def read_origen_series() -> pd.DataFrame:
    with driver.session(database=DB_NAME) as session:
        df = pd.DataFrame(session.run(Q_ORIGEN).data())

    if df.empty:
        raise ValueError("No se encontraron datos a nivel Entidad + Origen + Periodo.")

    df["cod_ef"] = df["cod_ef"].astype(str).str.strip()
    df["origen"] = df["origen"].astype(str).str.strip()
    df["serie_id"] = df["cod_ef"] + "|" + df["origen"]
    df["periodo_dt"] = pd.to_datetime(df["periodo"] + "-01", errors="coerce")

    for c in ["corte21", "cierre_mes", "delta"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["tiene_prefactura"] = df["tiene_prefactura"].fillna(False).astype(bool)
    df["tiene_cierre"] = df["tiene_cierre"].fillna(False).astype(bool)

    return df.sort_values(["serie_id", "periodo_dt"]).reset_index(drop=True)

def fit_sarimax_series(train: pd.DataFrame):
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
    df = read_origen_series()
    observed = df[df["tiene_prefactura"] & df["tiene_cierre"]].copy()
    future = df[df["tiene_prefactura"] & ~df["tiene_cierre"]].copy()

    print("Total observadas:", len(observed))
    print("Total futuras:", len(future))
    print("Series observadas:", observed["serie_id"].nunique())

    test_rows = []
    future_rows = []
    excluidas_cortas = 0
    excluidas_varianza = 0
    excluidas_modelo = 0
    excluidas_explosion = 0
    excluidas_nonfinite = 0

    print_block("2. ENTRENAMIENTO POR SERIE")

    for serie_id, grp in observed.groupby("serie_id"):
        grp = grp.sort_values("periodo_dt").copy()

        train = grp[grp["periodo_dt"] < TEST_START].copy()
        test = grp[grp["periodo_dt"] >= TEST_START].copy()

        if len(train) < MIN_TRAIN_POINTS or test.empty:
            excluidas_cortas += 1
            continue

        # excluir series casi constantes o degeneradas
        if train["cierre_mes"].nunique() <= 2 or train["cierre_mes"].std() == 0:
            excluidas_varianza += 1
            continue

        # quitar nulos por seguridad
        train = train.dropna(subset=["cierre_mes", "corte21"]).copy()
        test = test.dropna(subset=["cierre_mes", "corte21"]).copy()

        if len(train) < MIN_TRAIN_POINTS or test.empty:
            excluidas_cortas += 1
            continue

        try:
            fit = fit_sarimax_series(train)

            pred_test = fit.get_forecast(
                steps=len(test),
                exog=test[["corte21"]]
            ).predicted_mean

            pred_vals = np.asarray(pred_test.values, dtype=float)

            # 1. no finitos
            if not np.isfinite(pred_vals).all():
                print(f"Serie {serie_id} excluida por valores no finitos.")
                excluidas_nonfinite += 1
                continue

            # 2. explosión absoluta
            if np.any(np.abs(pred_vals) > MAX_ABS_PRED):
                print(f"Serie {serie_id} excluida por explosión numérica absoluta.")
                excluidas_explosion += 1
                continue

            # 3. explosión relativa contra escala real
            escala_real = max(train["cierre_mes"].abs().median(), 1.0)
            if np.any(np.abs(pred_vals) > escala_real * MAX_RATIO_PRED_VS_REAL):
                print(f"Serie {serie_id} excluida por explosión relativa.")
                excluidas_explosion += 1
                continue

            test_local = test.copy()
            test_local["cierre_pred"] = pred_vals
            test_local["delta_pred"] = test_local["cierre_pred"] - test_local["corte21"]
            test_local["error_cierre"] = test_local["cierre_pred"] - test_local["cierre_mes"]
            test_local["ape_cierre"] = np.abs(test_local["error_cierre"] / test_local["cierre_mes"]) * 100

            # 4. chequeo final de errores absurdos
            if not np.isfinite(test_local["cierre_pred"]).all():
                print(f"Serie {serie_id} excluida por predicción no finita.")
                excluidas_nonfinite += 1
                continue

            if np.any(np.abs(test_local["error_cierre"]) > escala_real * MAX_RATIO_PRED_VS_REAL):
                print(f"Serie {serie_id} excluida por error explosivo.")
                excluidas_explosion += 1
                continue

            test_rows.append(test_local)

            future_serie = future[future["serie_id"] == serie_id].sort_values("periodo_dt").copy()
            if not future_serie.empty:
                pred_future = fit.get_forecast(
                    steps=len(future_serie),
                    exog=future_serie[["corte21"]]
                ).predicted_mean

                pred_future_vals = np.asarray(pred_future.values, dtype=float)

                if (
                    np.isfinite(pred_future_vals).all()
                    and not np.any(np.abs(pred_future_vals) > MAX_ABS_PRED)
                    and not np.any(np.abs(pred_future_vals) > escala_real * MAX_RATIO_PRED_VS_REAL)
                ):
                    future_serie["cierre_pred"] = pred_future_vals
                    future_serie["delta_pred"] = future_serie["cierre_pred"] - future_serie["corte21"]
                    future_serie["modelo"] = "SARIMAX"
                    future_rows.append(future_serie)

        except Exception as e:
            print(f"Serie {serie_id} falló en SARIMAX: {e}")
            excluidas_modelo += 1
            continue

    if not test_rows:
        raise ValueError("No se pudieron generar predicciones test con SARIMAX después de filtrar series inestables.")

    test_pred = pd.concat(test_rows, ignore_index=True).sort_values(["serie_id", "periodo_dt"])

    print_block("3. RESUMEN DE EXCLUSIONES")
    print("Series excluidas por pocos datos:", excluidas_cortas)
    print("Series excluidas por baja varianza:", excluidas_varianza)
    print("Series excluidas por error de modelo:", excluidas_modelo)
    print("Series excluidas por explosión:", excluidas_explosion)
    print("Series excluidas por valores no finitos:", excluidas_nonfinite)
    print("Series finales evaluadas:", test_pred["serie_id"].nunique())

    print_block("4. MÉTRICAS TEST")
    print(f"RMSE delta:  {rmse(test_pred['delta'], test_pred['delta_pred']):,.2f}")
    print(f"MAE delta:   {mean_absolute_error(test_pred['delta'], test_pred['delta_pred']):,.2f}")
    print(f"RMSE cierre: {rmse(test_pred['cierre_mes'], test_pred['cierre_pred']):,.2f}")
    print(f"MAE cierre:  {mean_absolute_error(test_pred['cierre_mes'], test_pred['cierre_pred']):,.2f}")
    print(f"WMAPE cierre:{wmape(test_pred['cierre_mes'], test_pred['cierre_pred']):.2%}")

    print("\nPrimeras 20 predicciones test:")
    print(
        test_pred[
            ["cod_ef", "origen", "periodo", "corte21", "cierre_mes",
             "delta", "delta_pred", "cierre_pred", "error_cierre"]
        ].head(20).to_string(index=False)
    )

    print_block("5. RESUMEN POR SERIE")
    resumen = (
        test_pred.groupby(["cod_ef", "origen"])
        .agg(
            n=("serie_id", "count"),
            mae_cierre=("error_cierre", lambda s: np.abs(s).mean()),
            wmape_num=("error_cierre", lambda s: np.abs(s).sum()),
            wmape_den=("cierre_mes", "sum")
        )
        .reset_index()
    )
    resumen["wmape_cierre"] = resumen["wmape_num"] / resumen["wmape_den"]
    resumen = resumen.drop(columns=["wmape_num", "wmape_den"]).sort_values("mae_cierre", ascending=False)
    print(resumen.head(20).to_string(index=False))

    print_block("6. PREDICCIÓN FUTURA")
    if future_rows:
        future_pred = pd.concat(future_rows, ignore_index=True).sort_values(["serie_id", "periodo_dt"])
        print("Filas futuras:", len(future_pred))
        print(
            future_pred[
                ["cod_ef", "origen", "periodo", "corte21", "delta_pred", "cierre_pred"]
            ].head(20).to_string(index=False)
        )
    else:
        print("No se generaron predicciones futuras con SARIMAX.")

if __name__ == "__main__":
    try:
        main()
    finally:
        driver.close()