# ==============================================
# 09_visualizar_grafo_entidades.py
# Visualización 2D de entidades a partir de embeddings GDS
# ==============================================

import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from dotenv import load_dotenv
from neo4j import GraphDatabase

# =====================================================
# CONFIG
# =====================================================
DB_NAME = "achdb"

load_dotenv()

driver = GraphDatabase.driver(
    os.getenv("NEO4J_URI"),
    auth=(os.getenv("NEO4J_USER"), os.getenv("NEO4J_PASSWORD"))
)

Q_EMB = """
MATCH (e:Entidad)
WHERE e.gds_fastrp IS NOT NULL
RETURN
    toString(e.codEF) AS cod_ef,
    coalesce(toFloat(e.gds_degree), 0.0) AS gds_degree,
    coalesce(toFloat(e.gds_pagerank), 0.0) AS gds_pagerank,
    toFloat(e.gds_fastrp[0]) AS emb_0,
    toFloat(e.gds_fastrp[1]) AS emb_1,
    toFloat(e.gds_fastrp[2]) AS emb_2,
    toFloat(e.gds_fastrp[3]) AS emb_3,
    toFloat(e.gds_fastrp[4]) AS emb_4,
    toFloat(e.gds_fastrp[5]) AS emb_5,
    toFloat(e.gds_fastrp[6]) AS emb_6,
    toFloat(e.gds_fastrp[7]) AS emb_7
ORDER BY cod_ef
"""

def print_block(title: str):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

def main():
    print_block("1. LECTURA DE EMBEDDINGS DESDE NEO4J")

    with driver.session(database=DB_NAME) as session:
        df = pd.DataFrame(session.run(Q_EMB).data())

    if df.empty:
        raise ValueError("No se encontraron embeddings FastRP en Neo4j.")

    print("Entidades leídas:", len(df))
    print(df.head(10).to_string(index=False))

    print_block("2. PCA A 2 DIMENSIONES")

    emb_cols = [f"emb_{i}" for i in range(8)]
    X = df[emb_cols].values

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)

    df["x"] = coords[:, 0]
    df["y"] = coords[:, 1]

    print("Varianza explicada PC1:", round(pca.explained_variance_ratio_[0], 4))
    print("Varianza explicada PC2:", round(pca.explained_variance_ratio_[1], 4))
    print("Varianza total explicada:", round(pca.explained_variance_ratio_.sum(), 4))

    print_block("3. TABLA DE COORDENADAS")
    print(
        df[["cod_ef", "gds_degree", "gds_pagerank", "x", "y"]]
        .sort_values("gds_pagerank", ascending=False)
        .head(20)
        .to_string(index=False)
    )

    print_block("4. GRÁFICO")

    plt.figure(figsize=(12, 8))
    scatter = plt.scatter(
        df["x"],
        df["y"],
        s=80,
        c=df["gds_pagerank"],
        alpha=0.8
    )

    for _, row in df.iterrows():
        plt.text(
            row["x"] + 0.01,
            row["y"] + 0.01,
            row["cod_ef"],
            fontsize=8
        )

    plt.colorbar(scatter, label="PageRank")
    plt.title("Mapa 2D de entidades ACH a partir de embeddings FastRP")
    plt.xlabel("Componente principal 1")
    plt.ylabel("Componente principal 2")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    try:
        main()
    finally:
        driver.close()
        