# ==============================================
# 06b_xgboost_entidad_origen.py
# Modelo XGBoost
# Nivel: Entidad + Origen + Periodo
# ==============================================

import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from neo4j import GraphDatabase
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

pd.set_option("display.float_format", "{:,.2f}".format)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 260)

DB_NAME = "achdb"
TEST_START = pd.Timestamp("2024-01-01")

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
    (n_cierre > 0) AS tiene_cierre,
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

    num_cols = [
        "corte21", "cierre_mes", "delta",
        "gds_degree", "gds_pagerank",
        "gds_emb_0", "gds_emb_1", "gds_emb_2", "gds_emb_3",
        "gds_emb_4", "gds_emb_5", "gds_emb_6", "gds_emb_7"
    ]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["tiene_prefactura"] = df["tiene_prefactura"].fillna(False).astype(bool)
    df["tiene_cierre"] = df["tiene_cierre"].fillna(False).astype(bool)

    return df.sort_values(["serie_id", "periodo_dt"]).reset_index(drop=True)

def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    grp = df.groupby("serie_id")

    df["mes"] = df["periodo_dt"].dt.month
    df["anio"] = df["periodo_dt"].dt.year
    df["trimestre"] = df["periodo_dt"].dt.quarter

    df["lag1_corte21"] = grp["corte21"].shift(1)
    df["lag2_corte21"] = grp["corte21"].shift(2)
    df["lag1_cierre"] = grp["cierre_mes"].shift(1)
    df["lag2_cierre"] = grp["cierre_mes"].shift(2)
    df["lag1_delta"] = grp["delta"].shift(1)
    df["lag2_delta"] = grp["delta"].shift(2)

    df["roll3_delta_mean"] = grp["delta"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).mean()
    )
    df["roll3_corte21_mean"] = grp["corte21"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).mean()
    )

    df["pct_delta_prev"] = df["lag1_delta"] / df["lag1_corte21"]
    df["pct_delta_prev_2"] = df["lag2_delta"] / df["lag2_corte21"]
    df["ratio_prev_cierre_corte21"] = df["lag1_cierre"] / df["lag1_corte21"]
    df["diff_corte21_lag1"] = df["corte21"] - df["lag1_corte21"]
    df["diff_corte21_lag2"] = df["corte21"] - df["lag2_corte21"]

    return df.replace([np.inf, -np.inf], np.nan)

def get_feature_list():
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

def train_model(train_df: pd.DataFrame, features: list[str]) -> XGBRegressor:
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
    model.fit(train_df[features], train_df["delta"])
    return model

def evaluate_test(model: XGBRegressor, test_df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    test_df = test_df.copy()
    test_df["delta_pred"] = model.predict(test_df[features])
    test_df["cierre_pred"] = test_df["corte21"] + test_df["delta_pred"]
    test_df["error_delta"] = test_df["delta_pred"] - test_df["delta"]
    test_df["error_cierre"] = test_df["cierre_pred"] - test_df["cierre_mes"]
    test_df["ape_cierre"] = np.abs(test_df["error_cierre"] / test_df["cierre_mes"]) * 100
    return test_df

def recursive_future_predict(model: XGBRegressor, full_df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    df = full_df.copy().sort_values(["serie_id", "periodo_dt"]).reset_index(drop=True)
    future = df[df["tiene_prefactura"] & ~df["tiene_cierre"]].copy()
    if future.empty:
        return pd.DataFrame()

    results = []

    for serie_id, grp in df.groupby("serie_id", sort=False):
        grp = grp.sort_values("periodo_dt").copy().reset_index(drop=True)

        if not ((grp["periodo_dt"] < TEST_START) & grp["tiene_cierre"]).any():
            continue

        for idx in grp.index:
            row = grp.loc[idx]

            if not (row["tiene_prefactura"] and (not row["tiene_cierre"])):
                continue

            hist = grp.loc[:idx].copy()

            hist["mes"] = hist["periodo_dt"].dt.month
            hist["anio"] = hist["periodo_dt"].dt.year
            hist["trimestre"] = hist["periodo_dt"].dt.quarter
            hist["lag1_corte21"] = hist["corte21"].shift(1)
            hist["lag2_corte21"] = hist["corte21"].shift(2)
            hist["lag1_cierre"] = hist["cierre_mes"].shift(1)
            hist["lag2_cierre"] = hist["cierre_mes"].shift(2)
            hist["lag1_delta"] = hist["delta"].shift(1)
            hist["lag2_delta"] = hist["delta"].shift(2)
            hist["roll3_delta_mean"] = hist["delta"].shift(1).rolling(3, min_periods=1).mean()
            hist["roll3_corte21_mean"] = hist["corte21"].shift(1).rolling(3, min_periods=1).mean()
            hist["pct_delta_prev"] = hist["lag1_delta"] / hist["lag1_corte21"]
            hist["pct_delta_prev_2"] = hist["lag2_delta"] / hist["lag2_corte21"]
            hist["ratio_prev_cierre_corte21"] = hist["lag1_cierre"] / hist["lag1_corte21"]
            hist["diff_corte21_lag1"] = hist["corte21"] - hist["lag1_corte21"]
            hist["diff_corte21_lag2"] = hist["corte21"] - hist["lag2_corte21"]
            hist = hist.replace([np.inf, -np.inf], np.nan)

            row_feat = hist.loc[[idx], features].copy()
            if row_feat.isna().any(axis=1).iloc[0]:
                continue

            pred_delta = float(model.predict(row_feat)[0])
            pred_cierre = float(row["corte21"] + pred_delta)

            grp.loc[idx, "delta"] = pred_delta
            grp.loc[idx, "cierre_mes"] = pred_cierre
            grp.loc[idx, "tiene_cierre"] = True

            results.append({
                "serie_id": serie_id,
                "cod_ef": row["cod_ef"],
                "origen": row["origen"],
                "periodo": row["periodo"],
                "periodo_dt": row["periodo_dt"],
                "corte21": row["corte21"],
                "delta_pred": pred_delta,
                "cierre_pred": pred_cierre,
                "modelo": "XGBoost_GDS"
            })

    if not results:
        return pd.DataFrame()

    return pd.DataFrame(results).sort_values(["serie_id", "periodo_dt"])

def main():
    print_block("1. LECTURA DESDE NEO4J")
    df = read_origen_series()
    print("Total filas:", len(df))
    print("Entidades:", df["cod_ef"].nunique())
    print("Series Entidad-Origen:", df["serie_id"].nunique())
    print("Periodo min:", df["periodo_dt"].min())
    print("Periodo max:", df["periodo_dt"].max())

    neg = df[(df["tiene_prefactura"]) & (df["tiene_cierre"]) & (df["delta"] < 0)]
    print("Series con delta negativo:", len(neg))

    print_block("2. FEATURES TEMPORALES")
    df = add_temporal_features(df)
    features = get_feature_list()

    observed = df[df["tiene_prefactura"] & df["tiene_cierre"]].copy()
    train = observed[observed["periodo_dt"] < TEST_START].copy()
    test = observed[observed["periodo_dt"] >= TEST_START].copy()

    seen_series = set(train["serie_id"].unique())
    test = test[test["serie_id"].isin(seen_series)].copy()

    train = train.dropna(subset=features + ["delta"]).copy()
    test = test.dropna(subset=features + ["delta"]).copy()

    print("Filas train:", len(train))
    print("Filas test:", len(test))
    print("Series train:", train["serie_id"].nunique())
    print("Series test:", test["serie_id"].nunique())

    if train.empty or test.empty:
        raise ValueError("Train o test quedó vacío.")

    print_block("3. ENTRENAMIENTO XGBOOST")
    model = train_model(train, features)

    importance = pd.DataFrame({
        "feature": features,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)

    print("Top 12 features:")
    print(importance.head(12).to_string(index=False))

    print_block("4. EVALUACIÓN TEST")
    test_pred = evaluate_test(model, test, features)

    print(f"RMSE delta:  {rmse(test_pred['delta'], test_pred['delta_pred']):,.2f}")
    print(f"MAE delta:   {mean_absolute_error(test_pred['delta'], test_pred['delta_pred']):,.2f}")
    print(f"RMSE cierre: {rmse(test_pred['cierre_mes'], test_pred['cierre_pred']):,.2f}")
    print(f"MAE cierre:  {mean_absolute_error(test_pred['cierre_mes'], test_pred['cierre_pred']):,.2f}")
    print(f"WMAPE cierre:{wmape(test_pred['cierre_mes'], test_pred['cierre_pred']):.2%}")

    print("\nPrimeras 20 predicciones:")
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
    future_pred = recursive_future_predict(model, df, features)
    if future_pred.empty:
        print("No se generaron predicciones futuras.")
    else:
        print("Filas futuras:", len(future_pred))
        print(future_pred.head(20).to_string(index=False))


        # ============================================
    # EXPORTACIÓN PARA POWER BI
    # ============================================

    export_test = test_pred.copy()
    export_test["tipo"] = "VALIDACION"

    export_future = future_pred.copy()
    export_future["tipo"] = "FORECAST"

    export_df = pd.concat([export_test, export_future], ignore_index=True)

    export_df = export_df.rename(columns={
        "cierre_mes": "cierre_real"
    })

    export_df = export_df[
        [
            "cod_ef",
            "origen",
            "periodo",
            "corte21",
            "cierre_real",
            "cierre_pred",
            "delta_pred",
            "tipo",
            "modelo"
        ]
    ]

    export_df.to_csv(
        "predicciones_xgboost_entidad_origen.csv",
        index=False
    )

    print("\nCSV exportado: predicciones_xgboost_entidad_origen.csv")


if __name__ == "__main__":
    try:
        main()
    finally:
        driver.close() 