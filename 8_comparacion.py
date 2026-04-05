# ==============================================
# 08_comparacion.py
# Compara XGBoost vs SARIMAX directamente en terminal
# ==============================================

import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from neo4j import GraphDatabase
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX
import warnings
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

Q_XGB = """
MATCH (e:Entidad)-[:TIENE_CIERRE_MENSUAL]->(c:CierreMensualEntidad)-[:EN_PERIODO]->(p:Periodo)
RETURN
    toString(e.codEF) AS cod_ef,
    toString(p.id) AS periodo,
    toFloat(c.corte21) AS corte21,
    toFloat(c.cierre_mes) AS cierre_mes,
    toFloat(c.delta) AS delta,
    coalesce(c.tiene_prefactura, false) AS tiene_prefactura,
    coalesce(c.tiene_cierre, false) AS tiene_cierre,
    coalesce(toFloat(e.gds_degree), 0.0) AS gds_degree,
    coalesce(toFloat(e.gds_pagerank), 0.0) AS gds_pagerank,
    coalesce(toFloat(e.gds_fastrp[0]), 0.0) AS gds_emb_0,
    coalesce(toFloat(e.gds_fastrp[1]), 0.0) AS gds_emb_1,
    coalesce(toFloat(e.gds_fastrp[2]), 0.0) AS gds_emb_2,
    coalesce(toFloat(e.gds_fastrp[3]), 0.0) AS gds_emb_3,
    coalesce(toFloat(e.gds_fastrp[4]), 0.0) AS gds_emb_4,
    coalesce(toFloat(e.gds_fastrp[5]), 0.0) AS gds_emb_5,
    coalesce(toFloat(e.gds_fastrp[6]), 0.0) AS gds_emb_6,
    coalesce(toFloat(e.gds_fastrp[7]), 0.0) AS gds_emb_7
ORDER BY cod_ef, periodo
"""

Q_SARI = """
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

def wmape(y_true, y_pred):
    return np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true))

def read_df(query):
    with driver.session(database=DB_NAME) as session:
        df = pd.DataFrame(session.run(query).data())

    df["cod_ef"] = df["cod_ef"].astype(str).str.strip()
    df["periodo_dt"] = pd.to_datetime(df["periodo"] + "-01", errors="coerce")

    for c in [col for col in df.columns if col not in ["cod_ef", "periodo", "periodo_dt", "tiene_prefactura", "tiene_cierre"]]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["tiene_prefactura"] = df["tiene_prefactura"].fillna(False).astype(bool)
    df["tiene_cierre"] = df["tiene_cierre"].fillna(False).astype(bool)

    return df.sort_values(["cod_ef", "periodo_dt"]).reset_index(drop=True)

def add_xgb_features(df):
    df = df.copy()
    df["mes"] = df["periodo_dt"].dt.month
    df["trimestre"] = df["periodo_dt"].dt.quarter
    df["lag1_corte21"] = df.groupby("cod_ef")["corte21"].shift(1)
    df["lag2_corte21"] = df.groupby("cod_ef")["corte21"].shift(2)
    df["lag1_cierre"] = df.groupby("cod_ef")["cierre_mes"].shift(1)
    df["lag2_cierre"] = df.groupby("cod_ef")["cierre_mes"].shift(2)
    df["lag1_delta"] = df.groupby("cod_ef")["delta"].shift(1)
    df["lag2_delta"] = df.groupby("cod_ef")["delta"].shift(2)
    df["roll3_delta_mean"] = df.groupby("cod_ef")["delta"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    df["roll3_corte21_mean"] = df.groupby("cod_ef")["corte21"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    df["pct_delta_prev"] = df["lag1_delta"] / df["lag1_corte21"]
    df["pct_delta_prev_2"] = df["lag2_delta"] / df["lag2_corte21"]
    df["ratio_prev_cierre_corte21"] = df["lag1_cierre"] / df["lag1_corte21"]
    df["diff_corte21_lag1"] = df["corte21"] - df["lag1_corte21"]
    df["diff_corte21_lag2"] = df["corte21"] - df["lag2_corte21"]
    return df.replace([np.inf, -np.inf], np.nan)

def xgb_features():
    return [
        "corte21",
        "lag1_delta", "lag2_delta",
        "lag1_corte21", "lag2_corte21",
        "lag1_cierre", "lag2_cierre",
        "roll3_delta_mean", "roll3_corte21_mean",
        "pct_delta_prev", "pct_delta_prev_2",
        "ratio_prev_cierre_corte21",
        "diff_corte21_lag1", "diff_corte21_lag2",
        "mes", "trimestre",
        "gds_degree", "gds_pagerank",
        "gds_emb_0", "gds_emb_1", "gds_emb_2", "gds_emb_3",
        "gds_emb_4", "gds_emb_5", "gds_emb_6", "gds_emb_7"
    ]

def run_xgboost():
    df = read_df(Q_XGB)
    df = add_xgb_features(df)
    obs = df[df["tiene_prefactura"] & df["tiene_cierre"]].copy()

    train = obs[obs["periodo_dt"] < TEST_START].copy()
    test = obs[obs["periodo_dt"] >= TEST_START].copy()

    seen = set(train["cod_ef"].unique())
    test = test[test["cod_ef"].isin(seen)].copy()

    feats = xgb_features()
    train = train.dropna(subset=feats + ["delta"]).copy()
    test = test.dropna(subset=feats + ["delta"]).copy()

    model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.03,
        max_depth=4,
        min_child_weight=6,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.5,
        reg_lambda=2.0,
        objective="reg:squarederror",
        random_state=42
    )
    model.fit(train[feats], train["delta"])

    pred = np.maximum(model.predict(test[feats]), 0)
    out = test[["cod_ef", "periodo", "corte21", "cierre_mes", "delta"]].copy()
    out["delta_pred"] = pred
    out["cierre_pred"] = out["corte21"] + out["delta_pred"]
    return out

def fit_sarimax_entity(train):
    model = SARIMAX(
        endog=train["cierre_mes"],
        exog=train[["corte21"]],
        order=(1, 1, 1),
        seasonal_order=(0, 1, 1, 12),
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    return model.fit(disp=False)

def run_sarimax():
    df = read_df(Q_SARI)
    obs = df[df["tiene_prefactura"] & df["tiene_cierre"]].copy()

    rows = []
    for cod_ef, grp in obs.groupby("cod_ef"):
        grp = grp.sort_values("periodo_dt").copy()
        train = grp[grp["periodo_dt"] < TEST_START].copy()
        test = grp[grp["periodo_dt"] >= TEST_START].copy()

        if len(train) < MIN_TRAIN_POINTS or test.empty:
            continue

        try:
            fit = fit_sarimax_entity(train)
            pred = fit.get_forecast(steps=len(test), exog=test[["corte21"]]).predicted_mean
            test = test.copy()
            test["cierre_pred"] = np.maximum(pred.values, test["corte21"].values)
            test["delta_pred"] = test["cierre_pred"] - test["corte21"]
            rows.append(test[["cod_ef", "periodo", "corte21", "cierre_mes", "delta", "delta_pred", "cierre_pred"]])
        except Exception:
            continue

    if not rows:
        raise ValueError("SARIMAX no generó resultados.")

    return pd.concat(rows, ignore_index=True)

def metric_table(df, modelo):

    mape = (
        np.abs((df["cierre_mes"] - df["cierre_pred"]) / df["cierre_mes"])
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .mean() * 100
    )

    wmape_value = wmape(df["cierre_mes"], df["cierre_pred"]) * 100

    return {
        "modelo": modelo,
        "rmse_delta": rmse(df["delta"], df["delta_pred"]),
        "mae_delta": mean_absolute_error(df["delta"], df["delta_pred"]),
        "rmse_cierre": rmse(df["cierre_mes"], df["cierre_pred"]),
        "mae_cierre": mean_absolute_error(df["cierre_mes"], df["cierre_pred"]),
        "mape_cierre": mape,
        "wmape_cierre": wmape_value
    }

def main():
    print_block("1. EJECUCIÓN XGBOOST")
    xgb = run_xgboost()
    print("Filas evaluadas XGBoost:", len(xgb))

    print_block("2. EJECUCIÓN SARIMAX")
    sari = run_sarimax()
    print("Filas evaluadas SARIMAX:", len(sari))

    common = pd.merge(
        xgb[["cod_ef", "periodo"]].drop_duplicates(),
        sari[["cod_ef", "periodo"]].drop_duplicates(),
        on=["cod_ef", "periodo"],
        how="inner"
    )

    if common.empty:
        raise ValueError("No hay intersección de evaluación entre modelos.")

    xgb_eval = xgb.merge(common, on=["cod_ef", "periodo"], how="inner")
    sari_eval = sari.merge(common, on=["cod_ef", "periodo"], how="inner")

    print_block("3. COMPARACIÓN FINAL")
    comp = pd.DataFrame([
        metric_table(xgb_eval, "XGBoost_GDS"),
        metric_table(sari_eval, "SARIMAX")
    ]).sort_values(["rmse_cierre", "mae_cierre"])

    print(comp.to_string(index=False))

    best_model = comp.iloc[0]["modelo"]
    print(f"\nMejor modelo: {best_model}")

    print_block("4. EJEMPLOS DE PREDICCIÓN")
    if best_model == "XGBoost_GDS":
        best = xgb_eval.copy()
    else:
        best = sari_eval.copy()

    best["error_cierre"] = best["cierre_pred"] - best["cierre_mes"]
    print(best.head(20).to_string(index=False))

if __name__ == "__main__":
    try:
        main()
    finally:
        driver.close()