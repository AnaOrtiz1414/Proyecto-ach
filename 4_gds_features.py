# ==============================================
# 04_gds_features.py
# Proyección GDS entidad-entidad basada en similitud
# ==============================================

import os
import pandas as pd
from dotenv import load_dotenv
from neo4j import GraphDatabase

DB_NAME = "achdb"
GRAPH_NAME = "ach_entity_similarity_graph"

load_dotenv()

driver = GraphDatabase.driver(
    os.getenv("NEO4J_URI"),
    auth=(os.getenv("NEO4J_USER"), os.getenv("NEO4J_PASSWORD"))
)

def print_block(title: str):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

def run_df(query: str, params=None) -> pd.DataFrame:
    with driver.session(database=DB_NAME) as session:
        data = session.run(query, params or {}).data()
    return pd.DataFrame(data)

def main():
    print_block("1. VERIFICACIÓN DE GDS")
    print(run_df("RETURN gds.version() AS gds_version").to_string(index=False))

    print_block("2. LIMPIEZA DE PROYECCIÓN PREVIA")
    exists_df = run_df("""
    CALL gds.graph.exists($graph_name)
    YIELD exists
    RETURN exists
    """, {"graph_name": GRAPH_NAME})

    if not exists_df.empty and bool(exists_df.loc[0, "exists"]):
        print(run_df("""
        CALL gds.graph.drop($graph_name, false)
        YIELD graphName
        RETURN graphName
        """, {"graph_name": GRAPH_NAME}).to_string(index=False))
    else:
        print("No existe una proyección previa con ese nombre.")

    print_block("3. PROYECCIÓN GDS ENTIDAD-ENTIDAD")

    node_query = """
    MATCH (e:Entidad)
    RETURN id(e) AS id, ['Entidad'] AS labels
    """

    rel_query = """
    MATCH (e1:Entidad)-[:TIENE_DETALLE_CIERRE]->(:CierreMensualDetalle)-[:POR_ORIGEN]->(o:Origen)<-[:POR_ORIGEN]-(:CierreMensualDetalle)<-[:TIENE_DETALLE_CIERRE]-(e2:Entidad)
    WHERE id(e1) < id(e2)
    WITH e1, e2, count(DISTINCT o) AS w_origen
    MATCH (e1)-[:TIENE_DETALLE_CIERRE]->(:CierreMensualDetalle)-[:POR_ESTADO]->(s:Estado)<-[:POR_ESTADO]-(:CierreMensualDetalle)<-[:TIENE_DETALLE_CIERRE]-(e2)
    WITH e1, e2, w_origen, count(DISTINCT s) AS w_estado
    WITH e1, e2, (w_origen + w_estado) AS weight
    WHERE weight > 0
    RETURN id(e1) AS source, id(e2) AS target, 'SIMILAR' AS type, weight
    UNION
    MATCH (e1:Entidad)-[:TIENE_DETALLE_CIERRE]->(:CierreMensualDetalle)-[:POR_ORIGEN]->(o:Origen)<-[:POR_ORIGEN]-(:CierreMensualDetalle)<-[:TIENE_DETALLE_CIERRE]-(e2:Entidad)
    WHERE id(e1) < id(e2)
    WITH e1, e2, count(DISTINCT o) AS w_origen
    MATCH (e1)-[:TIENE_DETALLE_CIERRE]->(:CierreMensualDetalle)-[:POR_ESTADO]->(s:Estado)<-[:POR_ESTADO]-(:CierreMensualDetalle)<-[:TIENE_DETALLE_CIERRE]-(e2)
    WITH e1, e2, w_origen, count(DISTINCT s) AS w_estado
    WITH e1, e2, (w_origen + w_estado) AS weight
    WHERE weight > 0
    RETURN id(e2) AS source, id(e1) AS target, 'SIMILAR' AS type, weight
    """

    proj = run_df("""
    CALL gds.graph.project.cypher(
        $graph_name,
        $node_query,
        $rel_query,
        {validateRelationships: false}
    )
    YIELD graphName, nodeCount, relationshipCount
    RETURN graphName, nodeCount, relationshipCount
    """, {
        "graph_name": GRAPH_NAME,
        "node_query": node_query,
        "rel_query": rel_query
    })
    print(proj.to_string(index=False))

    print_block("4. DEGREE")
    print(run_df("""
    CALL gds.degree.write(
        $graph_name,
        {
            relationshipWeightProperty: 'weight',
            writeProperty: 'gds_degree'
        }
    )
    YIELD nodePropertiesWritten
    RETURN nodePropertiesWritten
    """, {"graph_name": GRAPH_NAME}).to_string(index=False))

    print_block("5. PAGERANK")
    print(run_df("""
    CALL gds.pageRank.write(
        $graph_name,
        {
            relationshipWeightProperty: 'weight',
            dampingFactor: 0.85,
            maxIterations: 20,
            writeProperty: 'gds_pagerank'
        }
    )
    YIELD nodePropertiesWritten, ranIterations
    RETURN nodePropertiesWritten, ranIterations
    """, {"graph_name": GRAPH_NAME}).to_string(index=False))

    print_block("6. FASTRP")
    print(run_df("""
    CALL gds.fastRP.write(
        $graph_name,
        {
            relationshipWeightProperty: 'weight',
            embeddingDimension: 8,
            iterationWeights: [0.8, 1.0, 1.0],
            normalizationStrength: 0.0,
            writeProperty: 'gds_fastrp'
        }
    )
    YIELD nodePropertiesWritten
    RETURN nodePropertiesWritten
    """, {"graph_name": GRAPH_NAME}).to_string(index=False))

    print_block("7. REVISIÓN DE FEATURES")
    print(run_df("""
    MATCH (e:Entidad)
    RETURN
        e.codEF AS cod_ef,
        e.gds_degree AS gds_degree,
        e.gds_pagerank AS gds_pagerank,
        e.gds_fastrp[0] AS emb_0,
        e.gds_fastrp[1] AS emb_1,
        e.gds_fastrp[2] AS emb_2,
        e.gds_fastrp[3] AS emb_3
    ORDER BY e.gds_pagerank DESC
    LIMIT 20
    """).to_string(index=False))

    print_block("8. DISPERSIÓN")
    print(run_df("""
    MATCH (e:Entidad)
    RETURN
        count(e) AS n_entidades,
        min(e.gds_degree) AS min_degree,
        max(e.gds_degree) AS max_degree,
        min(e.gds_pagerank) AS min_pagerank,
        max(e.gds_pagerank) AS max_pagerank
    """).to_string(index=False))

    print("\n✅ Features GDS recalculadas correctamente sobre una red entidad-entidad.")

if __name__ == "__main__":
    try:
        main()
    finally:
        driver.close()