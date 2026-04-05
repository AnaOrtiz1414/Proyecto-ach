import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import os
from dotenv import load_dotenv
from neo4j import GraphDatabase
from xgboost import XGBRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

# =========================================================
# CONFIG
# =========================================================
DB_NAME = "achdb"
TEST_START = pd.Timestamp("2024-01-01")
MIN_TRAIN_POINTS = 18

load_dotenv()

driver = GraphDatabase.driver(
    os.getenv("NEO4J_URI"),
    auth=(os.getenv("NEO4J_USER"), os.getenv("NEO4J_PASSWORD"))
)

# Mostrar números completos en terminal
pd.set_option("display.float_format", "{:,.0f}".format)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 260)

# =========================================================
# QUERIES
# =========================================================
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

# =========================================================
# UTILIDADES
# =========================================================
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

def read_df(query: str) -> pd.DataFrame:
    with driver.session(database=DB_NAME) as session:
        df = pd.DataFrame(session.run(query).data())

    if df.empty:
        raise ValueError("No se encontraron datos en Neo4j.")

    df["cod_ef"] = df["cod_ef"].astype(str).str.strip()
    df["periodo_dt"] = pd.to_datetime(df["periodo"] + "-01", errors="coerce")

    num_cols = [c for c in df.columns if c not in ["cod_ef", "periodo", "periodo_dt", "tiene_prefactura", "tiene_cierre"]]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["tiene_prefactura"] = df["tiene_prefactura"].fillna(False).astype(bool)
    df["tiene_cierre"] = df["tiene_cierre"].fillna(False).astype(bool)

    return df.sort_values(["cod_ef", "periodo_dt"]).reset_index(drop=True)

# =========================================================
# XGBOOST
# =========================================================
def add_xgb_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["mes"] = df["periodo_dt"].dt.month
    df["trimestre"] = df["periodo_dt"].dt.quarter

    df["lag1_corte21"] = df.groupby("cod_ef")["corte21"].shift(1)
    df["lag2_corte21"] = df.groupby("cod_ef")["corte21"].shift(2)
    df["lag1_cierre"] = df.groupby("cod_ef")["cierre_mes"].shift(1)
    df["lag2_cierre"] = df.groupby("cod_ef")["cierre_mes"].shift(2)
    df["lag1_delta"] = df.groupby("cod_ef")["delta"].shift(1)
    df["lag2_delta"] = df.groupby("cod_ef")["delta"].shift(2)

    df["roll3_delta_mean"] = (
        df.groupby("cod_ef")["delta"]
        .transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    )

    df["roll3_corte21_mean"] = (
        df.groupby("cod_ef")["corte21"]
        .transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    )

    df["pct_delta_prev"] = df["lag1_delta"] / df["lag1_corte21"]
    df["pct_delta_prev_2"] = df["lag2_delta"] / df["lag2_corte21"]
    df["ratio_prev_cierre_corte21"] = df["lag1_cierre"] / df["lag1_corte21"]
    df["diff_corte21_lag1"] = df["corte21"] - df["lag1_corte21"]
    df["diff_corte21_lag2"] = df["corte21"] - df["lag2_corte21"]

    return df.replace([np.inf, -np.inf], np.nan)

def xgb_feature_list():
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

def run_xgboost_validation():
    df = read_df(Q_XGB)
    df = add_xgb_features(df)

    observed = df[df["tiene_prefactura"] & df["tiene_cierre"]].copy()
    train = observed[observed["periodo_dt"] < TEST_START].copy()
    test = observed[observed["periodo_dt"] >= TEST_START].copy()

    seen_entities = set(train["cod_ef"].unique())
    test = test[test["cod_ef"].isin(seen_entities)].copy()

    feats = xgb_feature_list()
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

    test = test.copy()
    test["delta_pred"] = np.maximum(model.predict(test[feats]), 0)
    test["cierre_pred"] = test["corte21"] + test["delta_pred"]
    test["error_delta"] = test["delta_pred"] - test["delta"]
    test["error_cierre"] = test["cierre_pred"] - test["cierre_mes"]
    test["abs_error_cierre"] = np.abs(test["error_cierre"])
    test["ape_cierre"] = np.abs(test["error_cierre"] / test["cierre_mes"]) * 100

    return test, model

# =========================================================
# SARIMAX
# =========================================================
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

def run_sarimax_validation():
    df = read_df(Q_SARI)
    observed = df[df["tiene_prefactura"] & df["tiene_cierre"]].copy()

    rows = []

    for cod_ef, grp in observed.groupby("cod_ef"):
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
            test["error_delta"] = test["delta_pred"] - test["delta"]
            test["error_cierre"] = test["cierre_pred"] - test["cierre_mes"]
            test["abs_error_cierre"] = np.abs(test["error_cierre"])
            test["ape_cierre"] = np.abs(test["error_cierre"] / test["cierre_mes"]) * 100
            rows.append(test)

        except Exception as e:
            print(f"Entidad {cod_ef} falló en SARIMAX: {e}")

    if not rows:
        raise ValueError("SARIMAX no generó resultados.")

    return pd.concat(rows, ignore_index=True).sort_values(["cod_ef", "periodo_dt"])

# =========================================================
# REPORTES
# =========================================================
def report_metrics(df: pd.DataFrame, model_name: str):
    print_block(f"MÉTRICAS - {model_name}")

    print(f"Filas evaluadas : {len(df):,}")
    print(f"Entidades       : {df['cod_ef'].nunique():,}")
    print(f"RMSE cierre     : {rmse(df['cierre_mes'], df['cierre_pred']):,.0f}")
    print(f"MAE cierre      : {mean_absolute_error(df['cierre_mes'], df['cierre_pred']):,.0f}")
    print(f"WMAPE cierre    : {wmape(df['cierre_mes'], df['cierre_pred']):.2%}")

def report_table(df: pd.DataFrame, model_name: str, n=30):
    print_block(f"TABLA REAL VS PREDICHO - {model_name}")

    cols = [
        "cod_ef", "periodo", "corte21", "cierre_mes",
        "delta", "delta_pred", "cierre_pred", "error_cierre"
    ]

    out = df[cols].copy()
    for c in ["corte21", "cierre_mes", "delta", "delta_pred", "cierre_pred", "error_cierre"]:
        out[c] = out[c].round(0)

    print(out.head(n).to_string(index=False))

def report_entities(df: pd.DataFrame, model_name: str, top_n=15):
    print_block(f"PEOR DESEMPEÑO POR ENTIDAD - {model_name}")

    resumen = (
        df.groupby("cod_ef")
        .agg(
            n=("cod_ef", "count"),
            mae_cierre=("abs_error_cierre", "mean"),
            wmape_num=("abs_error_cierre", "sum"),
            wmape_den=("cierre_mes", "sum"),
        )
        .reset_index()
    )
    resumen["wmape_cierre"] = resumen["wmape_num"] / resumen["wmape_den"]
    resumen = resumen.drop(columns=["wmape_num", "wmape_den"]).sort_values("wmape_cierre", ascending=False)

    print(resumen.head(top_n).to_string(index=False))

def plot_entities(df: pd.DataFrame, model_name: str, entities=None):
    if entities is None:
        # 4 entidades con mayor volumen
        entities = (
            df.groupby("cod_ef")["cierre_mes"]
            .sum()
            .sort_values(ascending=False)
            .head(4)
            .index
            .tolist()
        )

    for ef in entities:
        dfe = df[df["cod_ef"] == ef].sort_values("periodo_dt").copy()

        plt.figure(figsize=(10, 5))
        plt.plot(dfe["periodo"], dfe["cierre_mes"], marker="o", label="Real")
        plt.plot(dfe["periodo"], dfe["cierre_pred"], marker="o", label="Predicción")

        plt.title(f"{model_name} - Entidad {ef}")
        plt.xlabel("Periodo")
        plt.ylabel("Cierre mensual")
        plt.xticks(rotation=45)
        plt.legend()
        plt.tight_layout()
        plt.show()

# =========================================================
# MAIN
# =========================================================
def main():
    print_block("VALIDACIÓN XGBOOST")
    xgb_df, _ = run_xgboost_validation()
    report_metrics(xgb_df, "XGBoost + GDS")
    report_table(xgb_df, "XGBoost + GDS", n=25)
    report_entities(xgb_df, "XGBoost + GDS", top_n=15)

    print_block("VALIDACIÓN SARIMAX")
    sari_df = run_sarimax_validation()
    report_metrics(sari_df, "SARIMAX")
    report_table(sari_df, "SARIMAX", n=25)
    report_entities(sari_df, "SARIMAX", top_n=15)

    # comparar solo intersección común
    common = pd.merge(
        xgb_df[["cod_ef", "periodo"]].drop_duplicates(),
        sari_df[["cod_ef", "periodo"]].drop_duplicates(),
        on=["cod_ef", "periodo"],
        how="inner"
    )

    xgb_eval = xgb_df.merge(common, on=["cod_ef", "periodo"], how="inner")
    sari_eval = sari_df.merge(common, on=["cod_ef", "periodo"], how="inner")

    print_block("COMPARACIÓN FINAL EN LA MISMA MUESTRA")
    comp = pd.DataFrame([
        {
            "modelo": "XGBoost_GDS",
            "rmse_cierre": rmse(xgb_eval["cierre_mes"], xgb_eval["cierre_pred"]),
            "mae_cierre": mean_absolute_error(xgb_eval["cierre_mes"], xgb_eval["cierre_pred"]),
            "wmape_cierre": wmape(xgb_eval["cierre_mes"], xgb_eval["cierre_pred"]),
        },
        {
            "modelo": "SARIMAX",
            "rmse_cierre": rmse(sari_eval["cierre_mes"], sari_eval["cierre_pred"]),
            "mae_cierre": mean_absolute_error(sari_eval["cierre_mes"], sari_eval["cierre_pred"]),
            "wmape_cierre": wmape(sari_eval["cierre_mes"], sari_eval["cierre_pred"]),
        }
    ]).sort_values(["wmape_cierre", "mae_cierre"])

    print(comp.to_string(index=False))

    best_model = comp.iloc[0]["modelo"]
    print(f"\nMejor modelo en muestra común: {best_model}")

    print_block("GRÁFICOS DE VALIDACIÓN")
    plot_entities(xgb_df, "XGBoost + GDS")
    plot_entities(sari_df, "SARIMAX")

if __name__ == "__main__":
    try:
        import os
        main()
    finally:
        driver.close()