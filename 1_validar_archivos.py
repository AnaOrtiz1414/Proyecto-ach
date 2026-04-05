import pandas as pd
from pathlib import Path

# =====================================================
# RUTAS
# =====================================================
BASE_DIR = Path("/Users/anaortiz/Documents/Universidad Central/Proyecto de grado/data")
CSV_PATH = BASE_DIR / "COMPILADO.csv"
XLSX_PATH = BASE_DIR / "consolidado_prefactura 01-21.xlsx"

# =====================================================
# FUNCIONES
# =====================================================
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


def print_block(title: str):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

# =====================================================
# 1. CARGA
# =====================================================
df_cierre = pd.read_csv(
    CSV_PATH,
    sep=";",
    encoding="latin1",
    dtype=str
).replace({"": None})

xls = pd.ExcelFile(XLSX_PATH)

print_block("HOJAS DISPONIBLES EN PREFÁCTURA")
print(xls.sheet_names)

sheet_pref = xls.sheet_names[0]

df_pref = pd.read_excel(
    XLSX_PATH,
    sheet_name=sheet_pref,
    dtype=str
).replace({"": None})

print_block("HOJA USADA PARA PREFÁCTURA")
print(sheet_pref)

# =====================================================
# 2. RENOMBRAR Y NORMALIZAR
# =====================================================
df_cierre = df_cierre.rename(columns={
    "Cod. EF": "cod_ef",
    "Nombre EF": "nombre_ef",
    "Origen": "origen",
    "Estado": "estado",
    "Registros": "registros",
    "FECHA_INICIO": "fecha_inicio",
    "FECHA_FIN": "fecha_fin"
})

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

# =====================================================
# 3. VALIDACIÓN ESTRUCTURAL
# =====================================================
print_block("VALIDACIÓN ESTRUCTURAL")

print("Filas cierre:", len(df_cierre))
print("Filas prefactura:", len(df_pref))

print("\nColumnas cierre:")
print(df_cierre.columns.tolist())

print("\nColumnas prefactura:")
print(df_pref.columns.tolist())

print("\nNulos en campos clave - cierre:")
print(df_cierre[["cod_ef", "periodo", "registros"]].isna().sum())

print("\nNulos en campos clave - prefactura:")
print(df_pref[["cod_ef", "periodo", "registros"]].isna().sum())

# =====================================================
# 4. VALIDACIÓN DE DUPLICADOS DETALLE
# =====================================================
print_block("DUPLICADOS A NIVEL DETALLE")

dup_cierre = df_cierre.duplicated(
    subset=["cod_ef", "periodo", "origen", "estado"],
    keep=False
).sum()

dup_pref = df_pref.duplicated(
    subset=["cod_ef", "periodo", "origen", "estado"],
    keep=False
).sum()

print("Duplicados detalle cierre:", dup_cierre)
print("Duplicados detalle prefactura:", dup_pref)

# =====================================================
# 5. AGREGAR A NIVEL ENTIDAD-PERIODO
# =====================================================
cierre_m = (
    df_cierre
    .groupby(["cod_ef", "periodo"], as_index=False)["registros"]
    .sum()
    .rename(columns={"registros": "cierre_mes"})
)

pref_m = (
    df_pref
    .groupby(["cod_ef", "periodo"], as_index=False)["registros"]
    .sum()
    .rename(columns={"registros": "corte21"})
)

# =====================================================
# 6. VALIDACIÓN DE DUPLICADOS AGREGADOS
# =====================================================
print_block("DUPLICADOS A NIVEL ENTIDAD-PERIODO")

dup_cierre_m = cierre_m.duplicated(subset=["cod_ef", "periodo"]).sum()
dup_pref_m = pref_m.duplicated(subset=["cod_ef", "periodo"]).sum()

print("Duplicados cierre agregado:", dup_cierre_m)
print("Duplicados prefactura agregada:", dup_pref_m)

# =====================================================
# 7. MERGE Y REGLAS DE NEGOCIO
# =====================================================
df = cierre_m.merge(pref_m, on=["cod_ef", "periodo"], how="outer")

df["cierre_mes"] = pd.to_numeric(df["cierre_mes"], errors="coerce")
df["corte21"] = pd.to_numeric(df["corte21"], errors="coerce")
df["delta"] = df["cierre_mes"] - df["corte21"]

df["flag_solo_cierre"] = df["cierre_mes"].notna() & df["corte21"].isna()
df["flag_solo_pref"] = df["cierre_mes"].isna() & df["corte21"].notna()
df["flag_ambos"] = df["cierre_mes"].notna() & df["corte21"].notna()

df["flag_negativos"] = (
    (df["cierre_mes"].fillna(0) < 0) |
    (df["corte21"].fillna(0) < 0)
)

df["flag_pref_mayor_cierre"] = (
    df["flag_ambos"] & (df["corte21"] > df["cierre_mes"])
)

# =====================================================
# 8. REPORTE PRINCIPAL
# =====================================================
print_block("REPORTE PRINCIPAL DE VALIDACIÓN")

print("Total entidad-periodo:", len(df))
print("Con ambos:", int(df["flag_ambos"].sum()))
print("Solo cierre:", int(df["flag_solo_cierre"].sum()))
print("Solo prefactura:", int(df["flag_solo_pref"].sum()))
print("Negativos:", int(df["flag_negativos"].sum()))
print("Prefactura > cierre:", int(df["flag_pref_mayor_cierre"].sum()))

# =====================================================
# 9. COBERTURA TEMPORAL
# =====================================================
print_block("COBERTURA TEMPORAL")

df["periodo_dt"] = pd.to_datetime(df["periodo"] + "-01", errors="coerce")

print("Periodo mínimo:", df["periodo_dt"].min())
print("Periodo máximo:", df["periodo_dt"].max())

historia = (
    df[df["flag_ambos"]]
    .groupby("cod_ef")
    .size()
    .reset_index(name="n_meses_con_ambos")
    .sort_values("n_meses_con_ambos")
)

print("\nEntidades totales:", df["cod_ef"].nunique())
print("Entidades con ambos:", historia["cod_ef"].nunique())

print("\nResumen de meses con ambos por entidad:")
print(historia["n_meses_con_ambos"].describe())

print("\nEntidades con menos de 12 meses de historia:")
menor_12 = historia[historia["n_meses_con_ambos"] < 12]
if menor_12.empty:
    print("Ninguna")
else:
    print(menor_12.to_string(index=False))

# =====================================================
# 10. CASOS CRÍTICOS
# =====================================================
print_block("CASOS CRÍTICOS")

casos_criticos = df[df["flag_pref_mayor_cierre"]].copy()

if casos_criticos.empty:
    print("No hay casos donde corte21 > cierre_mes")
else:
    print(
        casos_criticos[
            ["cod_ef", "periodo", "corte21", "cierre_mes", "delta"]
        ].sort_values(["cod_ef", "periodo"]).to_string(index=False)
    )