import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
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

wcss=[]
k_values=range(1,11)
for k in k_values:
    model=KMeans(
        k=k,
        max_iterations=100
    )
    model.fit(
        X_scaled
    )
    wcss.append(
        model.inertia(
            X_scaled
        )
    )

plt.figure(figsize=(8,5))
plt.plot(
    list(k_values),
    wcss,
    marker="o"
)
plt.xlabel(
    "Number of Clusters (K)"
)
plt.ylabel(
    "WCSS / Inertia"
)
plt.title(
    "Elbow Method for Optimal K"
)
plt.grid(True)
plt.savefig(
    "images/elbow.png"
)
plt.show()