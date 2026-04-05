import pandas as pd
import matplotlib.pyplot as plt

# ==============================
# CONFIGURACIÓN
# ==============================
CSV_PATH = "predicciones_xgboost_entidad.csv"
COD_EF_OBJETIVO = "2101"   # cambia este valor si quieres otra entidad
OUTPUT_PATH = "figura_6_2_real_vs_predicho_2101.png"

# ==============================
# LECTURA
# ==============================
df = pd.read_csv(CSV_PATH)

# Estandarizar nombres
df.columns = [c.strip() for c in df.columns]

print("Columnas detectadas:")
print(df.columns.tolist())

# ==============================
# AJUSTES DE TIPOS
# ==============================
df["cod_ef"] = df["cod_ef"].astype(str).str.strip()
df["periodo_dt"] = pd.to_datetime(df["periodo"].astype(str) + "-01", errors="coerce")

for col in ["corte21", "cierre_real", "cierre_pred", "delta_pred"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# ==============================
# FILTRO SOLO VALIDACIÓN 2024
# ==============================
df_plot = df[
    (df["cod_ef"] == COD_EF_OBJETIVO) &
    (df["periodo_dt"].dt.year == 2024) &
    (df["cierre_real"].notna()) &
    (df["cierre_pred"].notna())
].copy()

# Si tu CSV trae columna tipo, mejor usarla también
if "tipo" in df_plot.columns:
    df_plot = df_plot[df_plot["tipo"].astype(str).str.upper().str.contains("VALID")]

df_plot = df_plot.sort_values("periodo_dt")

if df_plot.empty:
    raise ValueError(
        f"No se encontraron registros para cod_ef={COD_EF_OBJETIVO} en validación 2024."
    )

print("\nRegistros usados para la figura:")
print(
    df_plot[["cod_ef", "periodo", "corte21", "cierre_real", "cierre_pred"]]
    .to_string(index=False)
)

# ==============================
# GRÁFICO
# ==============================
plt.figure(figsize=(11, 6))

plt.plot(
    df_plot["periodo_dt"],
    df_plot["cierre_real"],
    marker="o",
    linewidth=2,
    label="Cierre real"
)

plt.plot(
    df_plot["periodo_dt"],
    df_plot["cierre_pred"],
    marker="s",
    linewidth=2,
    linestyle="--",
    label="Cierre predicho"
)

plt.xticks(df_plot["periodo_dt"], df_plot["periodo"], rotation=45)
plt.xlabel("Periodo")
plt.ylabel("Valor del cierre mensual")
plt.title(
    f"Figura 6.2.1 Comparación entre cierre real y cierre predicho\n"
    f"Entidad representativa: {COD_EF_OBJETIVO}"
)
plt.legend()
plt.tight_layout()

plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
plt.show()

print(f"\nFigura guardada en: {OUTPUT_PATH}")