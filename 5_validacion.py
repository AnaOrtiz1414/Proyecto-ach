# ==============================================
# validacion.py
# ==============================================

import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from neo4j import GraphDatabase
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor


# =====================================================
# CONFIG
# =====================================================
load_dotenv()

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USER = os.getenv("NEO4J_USER")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
DB_NAME = "achdb"

driver = GraphDatabase.driver(
    NEO4J_URI,
    auth=(NEO4J_USER, NEO4J_PASSWORD)
)


# =====================================================
# QUERY RESUMEN
# =====================================================
Q_RESUMEN = """
MATCH (e:Entidad)-[:TIENE_CIERRE_MENSUAL]->(c:CierreMensualEntidad)-[:EN_PERIODO]->(p:Periodo)
RETURN
    e.codEF                    AS cod_ef,
    p.id                       AS periodo,
    c.corte21                  AS corte21,
    c.tiene_prefactura         AS tiene_prefactura,
    c.tiene_cierre             AS tiene_cierre,
    c.cierre_mes_raw           AS cierre_mes_raw,
    c.delta_raw                AS delta_raw,
    c.delta_pct_raw            AS delta_pct_raw,
    c.cierre_mes               AS cierre_mes,
    c.delta                    AS delta,
    c.delta_pct                AS delta_pct,
    c.swap_aplicado            AS swap_aplicado,
    c.ajuste_negativo          AS ajuste_negativo
ORDER BY cod_ef, periodo
"""


def read_summary():
    with driver.session(database=DB_NAME) as session:
        data = session.run(Q_RESUMEN).data()

    df = pd.DataFrame(data)

    if df.empty:
        raise ValueError("No se encontraron datos en Neo4j. Revisa load_graph.py.")

    df["cod_ef"] = df["cod_ef"].astype(str).str.strip()
    df["periodo"] = df["periodo"].astype(str).str.strip()
    df["periodo_dt"] = pd.to_datetime(df["periodo"] + "-01", errors="coerce")

    num_cols = [
        "corte21", "cierre_mes_raw", "delta_raw", "delta_pct_raw",
        "cierre_mes", "delta", "delta_pct"
    ]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    bool_cols = ["tiene_prefactura", "tiene_cierre", "swap_aplicado", "ajuste_negativo"]
    for col in bool_cols:
        df[col] = df[col].fillna(False).astype(bool)

    return df.sort_values(["cod_ef", "periodo_dt"]).reset_index(drop=True)


# =====================================================
# VALIDACIONES DE CALIDAD
# =====================================================
def run_quality_checks(df: pd.DataFrame):
    print("\n" + "=" * 60)
    print("VALIDACIONES DE CALIDAD DEL GRAFO")
    print("=" * 60)

    total = len(df)
    ambos = int((df["tiene_prefactura"] & df["tiene_cierre"]).sum())
    solo_cierre = int((~df["tiene_prefactura"] & df["tiene_cierre"]).sum())
    solo_pref = int((df["tiene_prefactura"] & ~df["tiene_cierre"]).sum())
    ajustes = int(df["ajuste_negativo"].sum())
    swaps = int(df["swap_aplicado"].sum())

    print(f"Total registros resumen: {total}")
    print(f"Con corte21 y cierre: {ambos}")
    print(f"Solo cierre: {solo_cierre}")
    print(f"Solo prefactura: {solo_pref}")
    print(f"Swap aplicado: {swaps}")
    print(f"Ajuste negativo marcado: {ajustes}")

    # 1. deltas ajustados negativos
    neg_adj = df[(df["tiene_prefactura"] & df["tiene_cierre"]) & (df["delta"] < 0)]
    print(f"\nDelta ajustado < 0: {len(neg_adj)}")
    if not neg_adj.empty:
        print(neg_adj[["cod_ef", "periodo", "corte21", "cierre_mes", "delta"]].to_string(index=False))

    # 2. cierres ajustados menores a corte21
    cierre_bad = df[(df["tiene_prefactura"] & df["tiene_cierre"]) & (df["cierre_mes"] < df["corte21"])]
    print(f"Cierre ajustado < corte21: {len(cierre_bad)}")
    if not cierre_bad.empty:
        print(cierre_bad[["cod_ef", "periodo", "corte21", "cierre_mes", "delta"]].to_string(index=False))

    # 3. ajuste_negativo marcado pero delta distinto de 0
    ajuste_inconsistente = df[df["ajuste_negativo"] & (df["delta"] != 0)]
    print(f"Ajuste negativo inconsistente: {len(ajuste_inconsistente)}")
    if not ajuste_inconsistente.empty:
        print(
            ajuste_inconsistente[
                ["cod_ef", "periodo", "corte21", "cierre_mes_raw", "cierre_mes", "delta_raw", "delta"]
            ].to_string(index=False)
        )

    # 4. cobertura temporal por entidad
    cobertura = (
        df.groupby("cod_ef")
        .agg(
            n_total=("periodo", "count"),
            n_train=("tiene_prefactura", lambda s: int(s.sum()))
        )
        .reset_index()
    )

    print("\nCobertura por entidad (primeras 10):")
    print(cobertura.head(10).to_string(index=False))

    assert len(neg_adj) == 0, "Existen deltas ajustados negativos."
    assert len(cierre_bad) == 0, "Existen cierres ajustados menores al corte21."

    return cobertura


# =====================================================
# BACKTEST RÁPIDO
# =====================================================
def run_backtest_xgb(df: pd.DataFrame):
    print("\n" + "=" * 60)
    print("BACKTEST RÁPIDO XGBOOST")
    print("=" * 60)

    base = df[df["tiene_prefactura"] & df["tiene_cierre"]].copy()
    base = base.sort_values(["cod_ef", "periodo_dt"]).reset_index(drop=True)

    # features temporales
    base["mes"] = base["periodo_dt"].dt.month
    base["anio"] = base["periodo_dt"].dt.year
    base["trimestre"] = base["periodo_dt"].dt.quarter

    base["lag1_corte21"] = base.groupby("cod_ef")["corte21"].shift(1)
    base["lag2_corte21"] = base.groupby("cod_ef")["corte21"].shift(2)

    base["lag1_cierre"] = base.groupby("cod_ef")["cierre_mes"].shift(1)
    base["lag2_cierre"] = base.groupby("cod_ef")["cierre_mes"].shift(2)

    base["lag1_delta"] = base.groupby("cod_ef")["delta"].shift(1)
    base["lag2_delta"] = base.groupby("cod_ef")["delta"].shift(2)

    base["roll3_delta_mean"] = (
        base.groupby("cod_ef")["delta"]
        .transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    )

    base["roll3_corte21_mean"] = (
        base.groupby("cod_ef")["corte21"]
        .transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    )

    base["ratio_corte21_cierre_prev"] = base["lag1_corte21"] / base["lag1_cierre"]
    base["ratio_delta_corte21_prev"] = base["lag1_delta"] / base["lag1_corte21"]

    base = base.replace([np.inf, -np.inf], np.nan)

    features = [
        "corte21",
        "lag1_delta", "lag2_delta",
        "lag1_corte21", "lag2_corte21",
        "lag1_cierre", "lag2_cierre",
        "roll3_delta_mean", "roll3_corte21_mean",
        "ratio_corte21_cierre_prev", "ratio_delta_corte21_prev",
        "mes", "trimestre"
    ]

    target = "delta"

    model_df = base.dropna(subset=features + [target]).copy()

    if model_df.empty:
        raise ValueError("No hay suficientes datos con lags para ejecutar el backtest.")

    split_date = pd.Timestamp("2024-01-01")

    train = model_df[model_df["periodo_dt"] < split_date].copy()
    test = model_df[model_df["periodo_dt"] >= split_date].copy()

    if train.empty or test.empty:
        raise ValueError("El split temporal dejó train o test vacío.")

    X_train = train[features]
    y_train = train[target]

    X_test = test[features]
    y_test = test[target]

    model = XGBRegressor(
        n_estimators=400,
        learning_rate=0.03,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )

    model.fit(X_train, y_train)

    pred_delta = model.predict(X_test)
    pred_delta = np.maximum(pred_delta, 0)

    pred_cierre = test["corte21"].values + pred_delta

    rmse_delta = mean_squared_error(y_test, pred_delta, squared=False)
    mae_delta = mean_absolute_error(y_test, pred_delta)

    rmse_cierre = mean_squared_error(test["cierre_mes"], pred_cierre, squared=False)
    mae_cierre = mean_absolute_error(test["cierre_mes"], pred_cierre)

    out = test[["cod_ef", "periodo", "corte21", "cierre_mes", "delta"]].copy()
    out["delta_pred"] = pred_delta
    out["cierre_pred"] = pred_cierre
    out["error_delta"] = out["delta_pred"] - out["delta"]
    out["error_cierre"] = out["cierre_pred"] - out["cierre_mes"]

    print(f"Filas train: {len(train)}")
    print(f"Filas test: {len(test)}")
    print(f"RMSE delta: {rmse_delta:,.2f}")
    print(f"MAE delta: {mae_delta:,.2f}")
    print(f"RMSE cierre: {rmse_cierre:,.2f}")
    print(f"MAE cierre: {mae_cierre:,.2f}")

    print("\nPrimeras predicciones:")
    print(out.head(15).to_string(index=False))

    out.to_csv("data/validacion_backtest_xgb.csv", index=False, encoding="utf-8-sig")
    print("\nArchivo exportado: data/validacion_backtest_xgb.csv")

    return out


# =====================================================
# MAIN
# =====================================================
def main():
    df = read_summary()
    run_quality_checks(df)
    run_backtest_xgb(df)
    driver.close()
    print("\n✅ Validación completada.")


if __name__ == "__main__":
    main()