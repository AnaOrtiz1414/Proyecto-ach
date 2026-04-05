<<<<<<< HEAD
# Proyecto-ach
=======
# Proyecto de grado - ACH Colombia

Pipeline analítico para consolidación de datos de facturación, construcción de grafo en Neo4j, generación de variables estructurales con Graph Data Science y comparación de modelos predictivos para estimar el cierre mensual a partir del corte del día 21.

## Objetivo del repositorio

Este repositorio reúne los scripts utilizados para:

1. validar la integridad de los archivos fuente;
2. reinicializar la base `achdb` en Neo4j;
3. cargar a Neo4j la información de cierre y prefacturación;
4. construir variables relacionales mediante GDS;
5. validar la calidad del grafo y del dataset consolidado;
6. entrenar y evaluar modelos XGBoost y SARIMAX;
7. comparar el desempeño de los enfoques a nivel entidad y entidad-origen;
8. generar figuras de soporte para la tesis.

---

## Estructura general

```text
.
├── data/
│   ├── COMPILADO.csv
│   └── consolidado_prefactura 01-21.xlsx
├── .env
├── requirements.txt
├── 1_validar_archivos.py
├── 2_reset_achdb.py
├── 3_load_graph.py
├── 4_gds_features.py
├── 5_validacion.py
├── 6_modelo_xgboost.py
├── 06b_xgboost_entidad_origen.py
├── 7_modelo_sarimax.py
├── 07b_sarimax_entidad_origen.py
├── 8_comparacion.py
├── 9_visualizar_grafo_entidades.py
├── 10_visualizar_red_neo4j_style.py
├── 11_figura_tesis.py
├── 12_validacion_visual.py
├── predicciones_xgboost_entidad.csv
├── predicciones_xgboost_entidad_origen.csv
├── figura_6_1_grafo_entidades.png
├── figura_6_2_real_vs_predicho_2101.png
└── figura_6_3_importancia.png
```

---

## Requisitos

Instalar dependencias:

```bash
pip install -r requirements.txt
```

Librerías principales:

- neo4j
- pandas
- python-dotenv
- tqdm
- xgboost
- lightgbm
- scikit-learn
- statsmodels
- plotly
- openpyxl
- chardet

---

## Variables de entorno

Crear un archivo `.env` con las credenciales de Neo4j:

```env
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=tu_password
```

La base de datos usada en todos los scripts es:

```text
achdb
```

---

## Datos de entrada

El proyecto utiliza dos fuentes principales dentro de la carpeta `data/`:

- `COMPILADO.csv`: cierre mensual histórico.
- `consolidado_prefactura 01-21.xlsx`: prefacturación acumulada al día 21.

Variables clave utilizadas en la integración:

- `Cod. EF`
- `Nombre EF`
- `Origen`
- `Estado`
- `Registros`
- `FECHA_INICIO`
- `FECHA_FIN`

---

## Flujo de ejecución recomendado

### 1. Validar archivos de entrada

```bash
python 1_validar_archivos.py
```

Valida:

- lectura de ambos archivos;
- estructura de columnas;
- nulos en campos clave;
- duplicados a nivel detalle;
- duplicados a nivel entidad-periodo;
- casos donde `corte21 > cierre_mes`.

### 2. Reiniciar la base Neo4j

```bash
python 2_reset_achdb.py
```

Hace limpieza completa de:

- nodos;
- relaciones;
- constraints;
- índices no internos.

### 3. Cargar el grafo base

```bash
python 3_load_graph.py
```

Construye en Neo4j:

- detalle crudo (`CierreMensualDetalle`);
- resumen por entidad (`CierreMensualEntidad`);
- resumen por serie (`CierreMensualSerie`);
- nodos `Entidad`, `Periodo`, `Origen` y `Estado`.

### 4. Calcular variables estructurales con GDS

```bash
python 4_gds_features.py
```

Genera:

- proyección `ach_entity_similarity_graph`;
- `gds_degree`;
- `gds_pagerank`;
- embeddings `gds_fastrp`.

### 5. Ejecutar validación técnica del dataset consolidado

```bash
python 5_validacion.py
```

Revisa:

- calidad de los nodos resumen;
- coherencia entre `corte21`, `cierre_mes` y `delta`;
- cobertura temporal por entidad;
- backtest rápido con XGBoost.

### 6. Entrenar XGBoost a nivel entidad

```bash
python 6_modelo_xgboost.py
```

Incluye:

- features temporales;
- variables relacionales GDS;
- evaluación en test desde `2024-01-01`;
- predicción futura recursiva.

### 7. Entrenar XGBoost a nivel entidad-origen

```bash
python 06b_xgboost_entidad_origen.py
```

Mismo enfoque del modelo anterior, pero con granularidad por serie `cod_ef + origen`.

### 8. Entrenar SARIMAX a nivel entidad

```bash
python 7_modelo_sarimax.py
```

Modelo por entidad con:

- `cierre_mes` como variable dependiente;
- `corte21` como variable exógena.

### 9. Entrenar SARIMAX a nivel entidad-origen

```bash
python 07b_sarimax_entidad_origen.py
```

Versión robusta contra:

- explosión numérica absoluta;
- explosión relativa;
- valores no finitos;
- series muy cortas o degeneradas.

### 10. Comparar XGBoost vs SARIMAX

```bash
python 8_comparacion.py
```

Compara ambos enfoques sobre muestra común con métricas como:

- RMSE;
- MAE;
- MAPE;
- WMAPE.

### 11. Generar visualizaciones

```bash
python 9_visualizar_grafo_entidades.py
python 10_visualizar_red_neo4j_style.py
python 11_figura_tesis.py
python 12_validacion_visual.py
```

Estas utilidades permiten:

- visualizar embeddings en 2D;
- representar la red estructural de entidades;
- producir figuras finales para el documento de tesis;
- revisar gráficamente validaciones de predicción.

---

## Descripción breve de cada script

| Script | Función principal |
|---|---|
| `1_validar_archivos.py` | Valida estructura y consistencia inicial de los archivos fuente. |
| `2_reset_achdb.py` | Limpia completamente la base `achdb` antes de recargar datos. |
| `3_load_graph.py` | Carga fuentes a Neo4j y construye detalle, resumen por entidad y resumen por serie. |
| `4_gds_features.py` | Calcula degree, PageRank y FastRP sobre la red de similitud entre entidades. |
| `5_validacion.py` | Ejecuta controles de calidad y un backtest rápido de validación. |
| `6_modelo_xgboost.py` | Entrena y evalúa XGBoost a nivel entidad. |
| `06b_xgboost_entidad_origen.py` | Entrena y evalúa XGBoost a nivel entidad-origen. |
| `7_modelo_sarimax.py` | Entrena y evalúa SARIMAX a nivel entidad. |
| `07b_sarimax_entidad_origen.py` | Entrena y evalúa SARIMAX por serie entidad-origen. |
| `8_comparacion.py` | Compara métricas de XGBoost y SARIMAX. |
| `9_visualizar_grafo_entidades.py` | Visualiza embeddings FastRP mediante PCA. |
| `10_visualizar_red_neo4j_style.py` | Genera red estilizada de similitud entre entidades. |
| `11_figura_tesis.py` | Construye figura compuesta final para la tesis. |
| `12_validacion_visual.py` | Genera tablas y gráficos de validación para revisión visual. |

---

## Modelo de datos en Neo4j

### Nodos principales

- `Entidad`
- `Periodo`
- `Origen`
- `Estado`
- `CierreMensualDetalle`
- `CierreMensualEntidad`
- `CierreMensualSerie`

### Variables estructurales generadas en `Entidad`

- `gds_degree`
- `gds_pagerank`
- `gds_fastrp[0..7]`

Estas variables se integran como features del modelo XGBoost.

---

## Salidas relevantes

### Archivos CSV

- `predicciones_xgboost_entidad.csv`
- `predicciones_xgboost_entidad_origen.csv`

### Figuras

- `figura_6_1_grafo_entidades.png`
- `figura_6_2_real_vs_predicho_2101.png`
- `figura_6_3_importancia.png`

---

## Convenciones metodológicas del proyecto

- La partición temporal de test inicia en `2024-01-01`.
- El objetivo de predicción se construye sobre `delta = cierre_mes - corte21`.
- Las predicciones futuras se generan solo cuando existe `corte21` y no existe `cierre_mes`.
- El nivel principal del análisis es `entidad-periodo`.
- El nivel `entidad-origen-periodo` se utiliza como contraste metodológico.

---

## Recomendaciones de uso

1. Validar siempre las fuentes antes de cargar el grafo.
2. Ejecutar `2_reset_achdb.py` antes de una recarga completa.
3. No correr modelos antes de ejecutar `4_gds_features.py`.
4. Verificar el archivo `.env` antes de cualquier conexión a Neo4j.
5. Mantener los nombres de archivos fuente sin cambios para evitar errores de ruta.

---

## Resultado esperado del pipeline

Al finalizar el flujo completo se obtiene:

- una base Neo4j estructurada y validada;
- variables relacionales listas para modelado;
- modelos XGBoost y SARIMAX evaluados;
- archivos de predicción para análisis y visualización;
- figuras listas para ser incorporadas en la tesis.
>>>>>>> 743a676c (Inicializa repositorio del proyecto de tesis)
