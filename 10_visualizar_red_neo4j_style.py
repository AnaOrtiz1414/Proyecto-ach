# ==============================================
# 10_visualizar_red_neo4j_style.py
# Visualización limpia tipo Neo4j
# ==============================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from sklearn.cluster import KMeans
from dotenv import load_dotenv
from neo4j import GraphDatabase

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

    print_block("1. NODOS Y ARISTAS")
    print("Nodos:", len(df_nodes))
    print("Aristas originales:", len(df_edges))

    # =========================
    # CLUSTERING
    # =========================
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

    # =========================
    # FILTRAR ARISTAS
    # Solo conexiones fuertes
    # =========================
    # usamos percentil 95 para limpiar mucho la red
    threshold = df_edges["weight"].quantile(0.95)
    df_edges_plot = df_edges[df_edges["weight"] >= threshold].copy()

    # garantizar que cada nodo tenga al menos una conexión fuerte si existe
    top_per_source = (
        df_edges.sort_values(["source", "weight"], ascending=[True, False])
        .groupby("source")
        .head(2)
    )
    df_edges_plot = pd.concat([df_edges_plot, top_per_source], ignore_index=True).drop_duplicates()

    print_block("3. FILTRO DE ARISTAS")
    print("Threshold peso:", round(threshold, 2))
    print("Aristas graficadas:", len(df_edges_plot))

    # =========================
    # GRAFO
    # =========================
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

    # =========================
    # LAYOUT MEJORADO
    # =========================
    pos = nx.spring_layout(
        G,
        seed=42,
        k=1.8,
        iterations=500,
        weight="weight"
    )

    # tamaños por pagerank
    pageranks = np.array([node_info[n]["pagerank"] for n in G.nodes()])
    sizes = 250 + (pageranks - pageranks.min()) / (pageranks.max() - pageranks.min() + 1e-9) * 1800

    # colores por cluster
    clusters = [node_info[n]["cluster"] for n in G.nodes()]

    # ancho de aristas
    edge_weights = [G[u][v]["weight"] for u, v in G.edges()]
    if edge_weights:
        ew = np.array(edge_weights)
        widths = 0.8 + (ew - ew.min()) / (ew.max() - ew.min() + 1e-9) * 4.2
    else:
        widths = 1.0

    # nodos importantes para etiquetar
    degree_series = pd.Series({n: node_info[n]["degree"] for n in G.nodes()})
    label_nodes = set(degree_series.sort_values(ascending=False).head(20).index)

    # =========================
    # GRÁFICO
    # =========================
    print_block("4. GRÁFICO")
    plt.figure(figsize=(16, 10))
    ax = plt.gca()
    ax.set_facecolor("#0b1220")
    plt.gcf().patch.set_facecolor("#0b1220")

    nx.draw_networkx_edges(
        G,
        pos,
        alpha=0.18,
        width=widths,
        edge_color="#94a3b8"
    )

    nodes = nx.draw_networkx_nodes(
        G,
        pos,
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
        font_size=9,
        font_color="white",
        font_weight="bold"
    )

    plt.title("Red de similitud estructural entre entidades ACH", color="white", fontsize=18)
    plt.axis("off")

    cbar = plt.colorbar(nodes, shrink=0.75)
    cbar.set_label("Cluster estructural", color="white")
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="white")

    plt.tight_layout()
    plt.show()

    print_block("5. NODOS MÁS CENTRALES")
    top_nodes = (
        df_nodes[["cod_ef", "gds_degree", "gds_pagerank", "cluster"]]
        .sort_values(["gds_pagerank", "gds_degree"], ascending=False)
        .head(20)
    )
    print(top_nodes.to_string(index=False))

if __name__ == "__main__":
    try:
        main()
    finally:
        driver.close()