# ==============================================
# 11_figura_tesis_grafo.py
# Figura final compuesta para tesis:
# A) Red estructural ACH
# B) Mapa 2D de embeddings FastRP
# ==============================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from sklearn.cluster import KMeans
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

Q_NODES = """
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

Q_EDGES = """
MATCH (e1:Entidad)-[:TIENE_DETALLE_CIERRE]->(:CierreMensualDetalle)-[:POR_ORIGEN]->(o:Origen)<-[:POR_ORIGEN]-(:CierreMensualDetalle)<-[:TIENE_DETALLE_CIERRE]-(e2:Entidad)
WHERE toString(e1.codEF) < toString(e2.codEF)
WITH e1, e2, count(DISTINCT o) AS w_origen
MATCH (e1)-[:TIENE_DETALLE_CIERRE]->(:CierreMensualDetalle)-[:POR_ESTADO]->(s:Estado)<-[:POR_ESTADO]-(:CierreMensualDetalle)<-[:TIENE_DETALLE_CIERRE]-(e2)
WITH toString(e1.codEF) AS source,
     toString(e2.codEF) AS target,
     w_origen,
     count(DISTINCT s) AS w_estado
WITH source, target, (w_origen + w_estado) AS weight
WHERE weight > 0
RETURN source, target, toFloat(weight) AS weight
ORDER BY weight DESC
"""

def print_block(title: str):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

def main():
    with driver.session(database=DB_NAME) as session:
        df_nodes = pd.DataFrame(session.run(Q_NODES).data())
        df_edges = pd.DataFrame(session.run(Q_EDGES).data())

    if df_nodes.empty:
        raise ValueError("No se encontraron nodos con embeddings.")
    if df_edges.empty:
        raise ValueError("No se encontraron aristas de similitud.")

    print_block("1. LECTURA DE DATOS")
    print("Nodos:", len(df_nodes))
    print("Aristas originales:", len(df_edges))

    # =====================================================
    # CLUSTERS SOBRE EMBEDDINGS
    # =====================================================
    emb_cols = [f"emb_{i}" for i in range(8)]
    X = df_nodes[emb_cols].values

    n_clusters = 4
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df_nodes["cluster"] = kmeans.fit_predict(X)

    print_block("2. RESUMEN DE CLUSTERS")
    resumen = (
        df_nodes.groupby("cluster")
        .agg(
            n_entidades=("cod_ef", "count"),
            pagerank_prom=("gds_pagerank", "mean"),
            degree_prom=("gds_degree", "mean")
        )
        .reset_index()
        .sort_values("cluster")
    )
    print(resumen.to_string(index=False))

    # =====================================================
    # PCA PARA EMBEDDINGS
    # =====================================================
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)
    df_nodes["pca_x"] = coords[:, 0]
    df_nodes["pca_y"] = coords[:, 1]

    print_block("3. PCA")
    print("Varianza PC1:", round(pca.explained_variance_ratio_[0], 4))
    print("Varianza PC2:", round(pca.explained_variance_ratio_[1], 4))
    print("Varianza total:", round(pca.explained_variance_ratio_.sum(), 4))

    # =====================================================
    # FILTRAR ARISTAS PARA VISUALIZACIÓN
    # =====================================================
    threshold = df_edges["weight"].quantile(0.95)
    df_edges_plot = df_edges[df_edges["weight"] >= threshold].copy()

    top_per_source = (
        df_edges.sort_values(["source", "weight"], ascending=[True, False])
        .groupby("source")
        .head(2)
    )

    df_edges_plot = pd.concat([df_edges_plot, top_per_source], ignore_index=True).drop_duplicates()

    print_block("4. FILTRO DE ARISTAS")
    print("Threshold peso:", round(threshold, 2))
    print("Aristas graficadas:", len(df_edges_plot))

    # =====================================================
    # GRAFO NETWORKX
    # =====================================================
    G = nx.Graph()

    node_info = {}
    for _, row in df_nodes.iterrows():
        node_info[row["cod_ef"]] = {
            "pagerank": row["gds_pagerank"],
            "degree": row["gds_degree"],
            "cluster": int(row["cluster"])
        }
        G.add_node(row["cod_ef"])

    for _, row in df_edges_plot.iterrows():
        G.add_edge(row["source"], row["target"], weight=row["weight"])

    pos = nx.spring_layout(
        G,
        seed=42,
        k=1.8,
        iterations=500,
        weight="weight"
    )

    # tamaños nodos
    pageranks = np.array([node_info[n]["pagerank"] for n in G.nodes()])
    sizes = 220 + (pageranks - pageranks.min()) / (pageranks.max() - pageranks.min() + 1e-9) * 1600

    clusters = [node_info[n]["cluster"] for n in G.nodes()]

    # anchos aristas
    edge_weights = [G[u][v]["weight"] for u, v in G.edges()]
    ew = np.array(edge_weights)
    widths = 0.6 + (ew - ew.min()) / (ew.max() - ew.min() + 1e-9) * 3.4

    # etiquetas solo para nodos más centrales
    top_nodes = (
        df_nodes[["cod_ef", "gds_degree", "gds_pagerank"]]
        .sort_values(["gds_pagerank", "gds_degree"], ascending=False)
        .head(20)["cod_ef"]
        .tolist()
    )
    label_nodes = set(top_nodes)

    # =====================================================
    # FIGURA COMPUESTA
    # =====================================================
    fig, axes = plt.subplots(1, 2, figsize=(20, 9))
    fig.patch.set_facecolor("#0b1220")

    # -------------------------
    # PANEL A: RED
    # -------------------------
    ax = axes[0]
    ax.set_facecolor("#0b1220")

    nx.draw_networkx_edges(
        G,
        pos,
        ax=ax,
        alpha=0.18,
        width=widths,
        edge_color="#94a3b8"
    )

    nodes = nx.draw_networkx_nodes(
        G,
        pos,
        ax=ax,
        node_size=sizes,
        node_color=clusters,
        cmap=plt.cm.Set2,
        alpha=0.95,
        linewidths=1.2,
        edgecolors="white"
    )

    labels = {n: n for n in G.nodes() if n in label_nodes}
    nx.draw_networkx_labels(
        G,
        pos,
        labels=labels,
        ax=ax,
        font_size=9,
        font_color="white",
        font_weight="bold"
    )

    ax.set_title("A. Red de similitud estructural ACH", color="white", fontsize=16)
    ax.axis("off")

    # -------------------------
    # PANEL B: EMBEDDINGS PCA
    # -------------------------
    ax2 = axes[1]
    ax2.set_facecolor("#0b1220")

    p_sizes = 80 + (df_nodes["gds_pagerank"] - df_nodes["gds_pagerank"].min()) / (
        df_nodes["gds_pagerank"].max() - df_nodes["gds_pagerank"].min() + 1e-9
    ) * 900

    sc = ax2.scatter(
        df_nodes["pca_x"],
        df_nodes["pca_y"],
        s=p_sizes,
        c=df_nodes["cluster"],
        cmap=plt.cm.Set2,
        alpha=0.95,
        edgecolors="white",
        linewidths=1.0
    )

    for _, row in df_nodes.iterrows():
        if row["cod_ef"] in label_nodes:
            ax2.text(
                row["pca_x"] + 0.01,
                row["pca_y"] + 0.01,
                row["cod_ef"],
                fontsize=9,
                color="white",
                fontweight="bold"
            )

    ax2.set_title("B. Espacio 2D de embeddings FastRP (PCA)", color="white", fontsize=16)
    ax2.set_xlabel("Componente principal 1", color="white")
    ax2.set_ylabel("Componente principal 2", color="white")
    ax2.tick_params(colors="white")
    for spine in ax2.spines.values():
        spine.set_color("white")
    ax2.grid(True, alpha=0.15, color="white")

    # barra color compartida
    cbar = fig.colorbar(sc, ax=axes.ravel().tolist(), shrink=0.82, pad=0.02)
    cbar.set_label("Cluster estructural", color="white")
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="white")

    plt.suptitle(
        "Representación estructural de entidades ACH mediante Graph Data Science",
        color="white",
        fontsize=18,
        y=0.98
    )

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()

    print_block("5. NODOS MÁS CENTRALES")
    print(
        df_nodes[["cod_ef", "gds_degree", "gds_pagerank", "cluster"]]
        .sort_values(["gds_pagerank", "gds_degree"], ascending=False)
        .head(20)
        .to_string(index=False)
    )

if __name__ == "__main__":
    try:
        main()
    finally:
        driver.close()