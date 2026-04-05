import pandas as pd
import matplotlib.pyplot as plt

data = {
    "feature": [
        "gds_emb_5",
        "gds_emb_0",
        "lag1_corte21",
        "corte21",
        "roll3_delta_mean",
        "lag2_corte21",
        "lag1_delta",
        "roll3_corte21_mean",
        "lag1_cierre",
        "lag2_delta",
        "gds_pagerank",
        "gds_degree"
    ],
    "importance": [
        0.27,
        0.25,
        0.12,
        0.11,
        0.08,
        0.07,
        0.03,
        0.02,
        0.02,
        0.01,
        0.00,
        0.00
    ]
}

df = pd.DataFrame(data).sort_values("importance", ascending=True)

plt.figure(figsize=(10, 6))
plt.barh(df["feature"], df["importance"])

plt.xlabel("Importancia")
plt.ylabel("Variable")
plt.title("Figura 6.2.2. Importancia de variables del modelo XGBoost + GDS")
plt.barh(df["feature"], df["importance"])

for i, v in enumerate(df["importance"]):
    plt.text(v + 0.002, i, f"{v:.2f}", va='center')
plt.tight_layout()
plt.savefig("figura_6_3_importancia.png", dpi=300, bbox_inches="tight")