import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from silhouette import silhouette_score
from model import KMeans

data=pd.read_csv(
    "data/store_customers.csv"
)
X=data[
    [
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ]
]

X=X.dropna()

scaler=StandardScaler()

X_scaled=scaler.fit_transform(
    X
)

k_values=range(2,11)

scores=[]

for k in k_values:
    model=KMeans(
        k=k,
        max_iterations=100
    )
    model.fit(
        X_scaled
    )
    score=silhouette_score(
        X_scaled,
        model.labels
    )
    scores.append(
        score
    )
    print(
        f"K={k}  Silhouette Score={score:.4f}"
    )

plt.figure(figsize=(8,5))
plt.plot(
    list(k_values),
    scores,
    marker="o"
)
plt.xlabel(
    "Number of Clusters (K)"
)
plt.ylabel(
    "Silhouette Score"
)
plt.title(
    "Silhouette Score vs K"
)
plt.grid(True)
plt.savefig(
    "images/silhouette.png"
)
plt.show()