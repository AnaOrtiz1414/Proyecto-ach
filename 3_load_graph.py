# ==============================================
# 03_load_graph.py
# Carga limpia a Neo4j sin alterar datos fuente
# Incluye:
# - detalle crudo
# - resumen por entidad
# - resumen por serie (Entidad + Origen + Estado)
# ==============================================

import os
import pandas as pd
import numpy as np
from dotenv import load_dotenv
from neo4j import GraphDatabase
from tqdm import tqdm

# =====================================================
# CONFIG
# =====================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

CSV_CIERRE_PATH = os.path.join(DATA_DIR, "COMPILADO.csv")
XLSX_PREF_PATH = os.path.join(DATA_DIR, "consolidado_prefactura 01-21.xlsx")

DB_NAME = "achdb"

load_dotenv()

driver = GraphDatabase.driver(
    os.getenv("NEO4J_URI"),
    auth=(os.getenv("NEO4J_USER"), os.getenv("NEO4J_PASSWORD"))
)

# =====================================================
# CONSTRAINTS
# =====================================================
CONSTRAINTS = [
    "CREATE CONSTRAINT ent_unique IF NOT EXISTS FOR (e:Entidad) REQUIRE e.codEF IS UNIQUE",
    "CREATE CONSTRAINT per_unique IF NOT EXISTS FOR (p:Periodo) REQUIRE p.id IS UNIQUE",
    "CREATE CONSTRAINT ori_unique IF NOT EXISTS FOR (o:Origen) REQUIRE o.nombre IS UNIQUE",
    "CREATE CONSTRAINT est_unique IF NOT EXISTS FOR (s:Estado) REQUIRE s.tipo IS UNIQUE",
    "CREATE CONSTRAINT cierre_det_unique IF NOT EXISTS FOR (d:CierreMensualDetalle) REQUIRE d.key IS UNIQUE",
    "CREATE CONSTRAINT cierre_ent_unique IF NOT EXISTS FOR (c:CierreMensualEntidad) REQUIRE c.key IS UNIQUE",
    "CREATE CONSTRAINT cierre_serie_unique IF NOT EXISTS FOR (c:CierreMensualSerie) REQUIRE c.key IS UNIQUE"
]

# =====================================================
# UTILIDADES
# =====================================================
def print_block(title: str):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

def chunk_list(lst, n=2000):
    for i in range(0, len(lst), n):
        yield lst[i:i + n]

def to_period(fecha_series: pd.Series) -> pd.Series:
    s = fecha_series.copy()

    dt = pd.to_datetime(s, errors="coerce", dayfirst=True)

    mask_na = dt.isna()
    if mask_na.any():
        s_text = s.astype(str).str.strip()
        dt2 = pd.to_datetime(s_text[mask_na], errors="coerce", format="mixed")
        dt.loc[mask_na] = dt2

    mask_na = dt.isna()
    if mask_na.any():
        num = pd.to_numeric(s[mask_na], errors="coerce")
        dt3 = pd.to_datetime(num, unit="D", origin="1899-12-30", errors="coerce")
        dt.loc[mask_na] = dt3

    return dt.dt.strftime("%Y-%m")

def ensure_constraints():
    with driver.session(database=DB_NAME) as session:
        for c in CONSTRAINTS:
            session.run(c)

# =====================================================
# LECTURA DE FUENTES
# =====================================================
def read_sources():
    # CIERRE
    df_cierre = pd.read_csv(
        CSV_CIERRE_PATH,
        sep=",",
        encoding="latin1",
        dtype=str
    ).replace({"": None})

    df_cierre = df_cierre.rename(columns={
        "Cod. EF": "cod_ef",
        "Nombre EF": "nombre_ef",
        "Origen": "origen",
        "Estado": "estado",
        "Registros": "registros",
        "FECHA_INICIO": "fecha_inicio",
        "FECHA_FIN": "fecha_fin"
    })

    # PREFACTURA
    xls = pd.ExcelFile(XLSX_PREF_PATH)
    sheet_pref = xls.sheet_names[0]

    df_pref = pd.read_excel(
        XLSX_PREF_PATH,
        sheet_name=sheet_pref,
        dtype=str
    ).replace({"": None})

    df_pref = df_pref.rename(columns={
        "Cod. EF": "cod_ef",
        "Nombre EF": "nombre_ef",
        "Origen": "origen",
        "Estado": "estado",
        "Registros": "registros",
        "FECHA_INICIO": "fecha_inicio",
        "FECHA_FIN": "fecha_fin"
    })

    for df in [df_cierre, df_pref]:
        df["cod_ef"] = df["cod_ef"].astype(str).str.strip()
        df["nombre_ef"] = df["nombre_ef"].astype(str).str.strip()
        df["origen"] = df["origen"].astype(str).str.strip()
        df["estado"] = df["estado"].astype(str).str.strip()
        df["registros"] = pd.to_numeric(df["registros"], errors="coerce")
        df["periodo"] = to_period(df["fecha_fin"])

    return df_cierre, df_pref, sheet_pref

# =====================================================
# VALIDACIÓN PREVIA
# =====================================================
def validate_sources(df_cierre: pd.DataFrame, df_pref: pd.DataFrame):
    print_block("VALIDACIÓN PREVIA A LA CARGA")

    print("Filas cierre:", len(df_cierre))
    print("Filas prefactura:", len(df_pref))

    print("\nNulos clave cierre:")
    print(df_cierre[["cod_ef", "periodo", "registros"]].isna().sum())

    print("\nNulos clave prefactura:")
    print(df_pref[["cod_ef", "periodo", "registros"]].isna().sum())

    cierre_m = (
        df_cierre
        .dropna(subset=["cod_ef", "periodo"])
        .groupby(["cod_ef", "periodo"], as_index=False)["registros"]
        .sum()
        .rename(columns={"registros": "cierre_mes"})
    )

    pref_m = (
        df_pref
        .dropna(subset=["cod_ef", "periodo"])
        .groupby(["cod_ef", "periodo"], as_index=False)["registros"]
        .sum()
        .rename(columns={"registros": "corte21"})
    )

    df_val = cierre_m.merge(pref_m, on=["cod_ef", "periodo"], how="outer")
    df_val["cierre_mes"] = pd.to_numeric(df_val["cierre_mes"], errors="coerce")
    df_val["corte21"] = pd.to_numeric(df_val["corte21"], errors="coerce")
    df_val["delta"] = df_val["cierre_mes"] - df_val["corte21"]

    flag_ambos = df_val["cierre_mes"].notna() & df_val["corte21"].notna()
    flag_solo_cierre = df_val["cierre_mes"].notna() & df_val["corte21"].isna()
    flag_solo_pref = df_val["cierre_mes"].isna() & df_val["corte21"].notna()
    flag_negativos = (
        (df_val["cierre_mes"].fillna(0) < 0) |
        (df_val["corte21"].fillna(0) < 0)
    )
    flag_pref_gt_cierre = flag_ambos & (df_val["corte21"] > df_val["cierre_mes"])

    print("\nTotal entidad-periodo:", len(df_val))
    print("Con ambos:", int(flag_ambos.sum()))
    print("Solo cierre:", int(flag_solo_cierre.sum()))
    print("Solo prefactura:", int(flag_solo_pref.sum()))
    print("Negativos:", int(flag_negativos.sum()))
    print("Prefactura > cierre:", int(flag_pref_gt_cierre.sum()))

    if flag_pref_gt_cierre.any():
        print("\n⚠️ Casos detectados donde corte21 > cierre_mes:")
        print(
            df_val.loc[flag_pref_gt_cierre, ["cod_ef", "periodo", "corte21", "cierre_mes", "delta"]]
            .sort_values(["cod_ef", "periodo"])
            .to_string(index=False)
        )

# =====================================================
# CYPHER
# =====================================================
UPSERT_DETALLE = """
UNWIND $rows AS row

MERGE (e:Entidad {codEF: row.cod_ef})
SET e.nombre = row.nombre_ef

MERGE (p:Periodo {id: row.periodo})
MERGE (o:Origen {nombre: row.origen})
MERGE (s:Estado {tipo: row.estado})

MERGE (d:CierreMensualDetalle {key: row.key})
SET d.cantidad   = toFloat(row.cantidad),
    d.tipo_corte = row.tipo_corte,
    d.periodo    = row.periodo,
    d.ts         = datetime()

MERGE (e)-[:TIENE_DETALLE_CIERRE]->(d)
MERGE (d)-[:EN_PERIODO]->(p)
MERGE (d)-[:POR_ORIGEN]->(o)
MERGE (d)-[:POR_ESTADO]->(s)
"""

UPSERT_RESUMEN = """
UNWIND $rows AS row

MERGE (e:Entidad {codEF: row.cod_ef})
SET e.nombre = row.nombre_ef

MERGE (p:Periodo {id: row.periodo})

MERGE (c:CierreMensualEntidad {key: row.key})
SET c.corte21          = CASE WHEN row.corte21_is_null THEN NULL ELSE toFloat(row.corte21) END,
    c.cierre_mes       = CASE WHEN row.cierre_is_null THEN NULL ELSE toFloat(row.cierre_mes) END,
    c.delta            = CASE WHEN row.delta_is_null THEN NULL ELSE toFloat(row.delta) END,
    c.delta_pct        = CASE WHEN row.delta_pct_is_null THEN NULL ELSE toFloat(row.delta_pct) END,
    c.tiene_prefactura = row.tiene_prefactura,
    c.tiene_cierre     = row.tiene_cierre,
    c.ts               = datetime()

MERGE (e)-[:TIENE_CIERRE_MENSUAL]->(c)
MERGE (c)-[:EN_PERIODO]->(p)
"""

UPSERT_SERIE = """
UNWIND $rows AS row

MERGE (e:Entidad {codEF: row.cod_ef})
SET e.nombre = row.nombre_ef

MERGE (p:Periodo {id: row.periodo})
MERGE (o:Origen {nombre: row.origen})
MERGE (s:Estado {tipo: row.estado})

MERGE (c:CierreMensualSerie {key: row.key})
SET c.corte21          = CASE WHEN row.corte21_is_null THEN NULL ELSE toFloat(row.corte21) END,
    c.cierre_mes       = CASE WHEN row.cierre_is_null THEN NULL ELSE toFloat(row.cierre_mes) END,
    c.delta            = CASE WHEN row.delta_is_null THEN NULL ELSE toFloat(row.delta) END,
    c.delta_pct        = CASE WHEN row.delta_pct_is_null THEN NULL ELSE toFloat(row.delta_pct) END,
    c.tiene_prefactura = row.tiene_prefactura,
    c.tiene_cierre     = row.tiene_cierre,
    c.ts               = datetime()

MERGE (e)-[:TIENE_CIERRE_SERIE]->(c)
MERGE (c)-[:EN_PERIODO]->(p)
MERGE (c)-[:POR_ORIGEN]->(o)
MERGE (c)-[:POR_ESTADO]->(s)
"""

# =====================================================
# CONSTRUCCIÓN DE FILAS
# =====================================================
def build_detail_rows(df_cierre: pd.DataFrame, df_pref: pd.DataFrame):
    rows_detalle = []

    for df, tipo in [(df_cierre, "cierre"), (df_pref, "corte21")]:
        df = df.dropna(subset=["cod_ef", "periodo"])

        for r in df.itertuples(index=False):
            key = f"{r.cod_ef}|{r.periodo}|{r.origen}|{r.estado}|{tipo}"

            rows_detalle.append({
                "key": key,
                "cod_ef": str(r.cod_ef),
                "nombre_ef": None if pd.isna(r.nombre_ef) else str(r.nombre_ef),
                "periodo": str(r.periodo),
                "origen": None if pd.isna(r.origen) else str(r.origen),
                "estado": None if pd.isna(r.estado) else str(r.estado),
                "cantidad": 0.0 if pd.isna(r.registros) else float(r.registros),
                "tipo_corte": tipo
            })

    return rows_detalle

def build_summary_rows(df_cierre: pd.DataFrame, df_pref: pd.DataFrame):
    df_nombres = pd.concat([df_cierre[["cod_ef", "nombre_ef"]], df_pref[["cod_ef", "nombre_ef"]]])
    dict_nombres = (
        df_nombres.dropna(subset=["cod_ef"])
        .drop_duplicates("cod_ef")
        .set_index("cod_ef")["nombre_ef"]
        .to_dict()
    )

    cierre_m = (
        df_cierre
        .dropna(subset=["cod_ef", "periodo"])
        .groupby(["cod_ef", "periodo"], as_index=False)["registros"]
        .sum()
        .rename(columns={"registros": "cierre_mes"})
    )

    pref_m = (
        df_pref
        .dropna(subset=["cod_ef", "periodo"])
        .groupby(["cod_ef", "periodo"], as_index=False)["registros"]
        .sum()
        .rename(columns={"registros": "corte21"})
    )

    df_merge = pref_m.merge(cierre_m, on=["cod_ef", "periodo"], how="outer")

    df_merge["corte21"] = pd.to_numeric(df_merge["corte21"], errors="coerce")
    df_merge["cierre_mes"] = pd.to_numeric(df_merge["cierre_mes"], errors="coerce")

    df_merge["tiene_prefactura"] = ~df_merge["corte21"].isna()
    df_merge["tiene_cierre"] = ~df_merge["cierre_mes"].isna()

    df_merge["delta"] = np.where(
        df_merge["tiene_prefactura"] & df_merge["tiene_cierre"],
        df_merge["cierre_mes"] - df_merge["corte21"],
        np.nan
    )

    df_merge["delta_pct"] = np.where(
        df_merge["tiene_prefactura"] &
        df_merge["tiene_cierre"] &
        (df_merge["corte21"] > 0),
        (df_merge["delta"] / df_merge["corte21"]) * 100.0,
        np.nan
    )

    rows_resumen = []
    for r in df_merge.itertuples(index=False):
        key = f"{r.cod_ef}|{r.periodo}"
        nombre_entidad = dict_nombres.get(str(r.cod_ef), None)

        rows_resumen.append({
            "key": key,
            "cod_ef": str(r.cod_ef),
            "nombre_ef": nombre_entidad,
            "periodo": str(r.periodo),

            "corte21": None if pd.isna(r.corte21) else float(r.corte21),
            "corte21_is_null": bool(pd.isna(r.corte21)),

            "cierre_mes": None if pd.isna(r.cierre_mes) else float(r.cierre_mes),
            "cierre_is_null": bool(pd.isna(r.cierre_mes)),

            "delta": None if pd.isna(r.delta) else float(r.delta),
            "delta_is_null": bool(pd.isna(r.delta)),

            "delta_pct": None if pd.isna(r.delta_pct) else float(r.delta_pct),
            "delta_pct_is_null": bool(pd.isna(r.delta_pct)),

            "tiene_prefactura": bool(r.tiene_prefactura),
            "tiene_cierre": bool(r.tiene_cierre)
        })

    return df_merge, rows_resumen

def build_series_rows(df_cierre: pd.DataFrame, df_pref: pd.DataFrame):
    df_nombres = pd.concat([
        df_cierre[["cod_ef", "nombre_ef"]],
        df_pref[["cod_ef", "nombre_ef"]]
    ])
    dict_nombres = (
        df_nombres.dropna(subset=["cod_ef"])
        .drop_duplicates("cod_ef")
        .set_index("cod_ef")["nombre_ef"]
        .to_dict()
    )

    cierre_s = (
        df_cierre
        .dropna(subset=["cod_ef", "periodo", "origen", "estado"])
        .groupby(["cod_ef", "periodo", "origen", "estado"], as_index=False)["registros"]
        .sum()
        .rename(columns={"registros": "cierre_mes"})
    )

    pref_s = (
        df_pref
        .dropna(subset=["cod_ef", "periodo", "origen", "estado"])
        .groupby(["cod_ef", "periodo", "origen", "estado"], as_index=False)["registros"]
        .sum()
        .rename(columns={"registros": "corte21"})
    )

    df_merge = pref_s.merge(
        cierre_s,
        on=["cod_ef", "periodo", "origen", "estado"],
        how="outer"
    )

    df_merge["corte21"] = pd.to_numeric(df_merge["corte21"], errors="coerce")
    df_merge["cierre_mes"] = pd.to_numeric(df_merge["cierre_mes"], errors="coerce")

    df_merge["tiene_prefactura"] = ~df_merge["corte21"].isna()
    df_merge["tiene_cierre"] = ~df_merge["cierre_mes"].isna()

    df_merge["delta"] = np.where(
        df_merge["tiene_prefactura"] & df_merge["tiene_cierre"],
        df_merge["cierre_mes"] - df_merge["corte21"],
        np.nan
    )

    df_merge["delta_pct"] = np.where(
        df_merge["tiene_prefactura"] &
        df_merge["tiene_cierre"] &
        (df_merge["corte21"] > 0),
        (df_merge["delta"] / df_merge["corte21"]) * 100.0,
        np.nan
    )

    rows_series = []
    for r in df_merge.itertuples(index=False):
        key = f"{r.cod_ef}|{r.periodo}|{r.origen}|{r.estado}"
        nombre_entidad = dict_nombres.get(str(r.cod_ef), None)

        rows_series.append({
            "key": key,
            "cod_ef": str(r.cod_ef),
            "nombre_ef": nombre_entidad,
            "periodo": str(r.periodo),
            "origen": None if pd.isna(r.origen) else str(r.origen),
            "estado": None if pd.isna(r.estado) else str(r.estado),

            "corte21": None if pd.isna(r.corte21) else float(r.corte21),
            "corte21_is_null": bool(pd.isna(r.corte21)),

            "cierre_mes": None if pd.isna(r.cierre_mes) else float(r.cierre_mes),
            "cierre_is_null": bool(pd.isna(r.cierre_mes)),

            "delta": None if pd.isna(r.delta) else float(r.delta),
            "delta_is_null": bool(pd.isna(r.delta)),

            "delta_pct": None if pd.isna(r.delta_pct) else float(r.delta_pct),
            "delta_pct_is_null": bool(pd.isna(r.delta_pct)),

            "tiene_prefactura": bool(r.tiene_prefactura),
            "tiene_cierre": bool(r.tiene_cierre)
        })

    return df_merge, rows_series

# =====================================================
# CARGA A NEO4J
# =====================================================
def load_all(df_cierre: pd.DataFrame, df_pref: pd.DataFrame):
    # 1. DETALLE CRUDO
    rows_detalle = build_detail_rows(df_cierre, df_pref)

    with driver.session(database=DB_NAME) as session:
        for chunk in tqdm(chunk_list(rows_detalle), desc="Cargando Detalle"):
            session.run(UPSERT_DETALLE, rows=chunk)

    # 2. RESUMEN POR ENTIDAD
    df_merge, rows_resumen = build_summary_rows(df_cierre, df_pref)

    with driver.session(database=DB_NAME) as session:
        for chunk in tqdm(chunk_list(rows_resumen), desc="Cargando Resumen Entidad"):
            session.run(UPSERT_RESUMEN, rows=chunk)

    # 3. RESUMEN POR SERIE (Entidad + Origen + Estado)
    df_series, rows_series = build_series_rows(df_cierre, df_pref)

    with driver.session(database=DB_NAME) as session:
        for chunk in tqdm(chunk_list(rows_series), desc="Cargando Resumen Serie"):
            session.run(UPSERT_SERIE, rows=chunk)

    # REPORTE
    total_resumen = len(df_merge)
    total_con_ambos = int((df_merge["tiene_prefactura"] & df_merge["tiene_cierre"]).sum())
    total_solo_cierre = int((~df_merge["tiene_prefactura"] & df_merge["tiene_cierre"]).sum())
    total_solo_pref = int((df_merge["tiene_prefactura"] & ~df_merge["tiene_cierre"]).sum())
    total_pref_gt_cierre = int(
        ((df_merge["tiene_prefactura"] & df_merge["tiene_cierre"]) & (df_merge["corte21"] > df_merge["cierre_mes"])).sum()
    )

    total_series = len(df_series)
    total_series_ambos = int((df_series["tiene_prefactura"] & df_series["tiene_cierre"]).sum())

    print_block("RESUMEN DE CARGA A NEO4J")
    print(f"Filas resumen entidad: {total_resumen}")
    print(f"Con corte21 y cierre (entidad): {total_con_ambos}")
    print(f"Solo cierre (entidad): {total_solo_cierre}")
    print(f"Solo prefactura (entidad): {total_solo_pref}")
    print(f"Prefactura > cierre (entidad): {total_pref_gt_cierre}")
    print(f"Filas serie entidad-origen-estado: {total_series}")
    print(f"Series con corte21 y cierre: {total_series_ambos}")

# =====================================================
# MAIN
# =====================================================
def main():
    ensure_constraints()
    df_cierre, df_pref, sheet_pref = read_sources()

    print_block("FUENTES LEÍDAS")
    print("Archivo cierre:", CSV_CIERRE_PATH)
    print("Archivo prefactura:", XLSX_PREF_PATH)
    print("Hoja usada prefactura:", sheet_pref)

    validate_sources(df_cierre, df_pref)
    load_all(df_cierre, df_pref)

    print("\n✅ Carga completada correctamente en Neo4j.")

if __name__ == "__main__":
    try:
        main()
    finally:
        driver.close()
