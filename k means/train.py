import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from model import KMeans

data=pd.read_csv("data/store_customers.csv")

X=data[
    [
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ]
]

X=X.dropna()

scaler=StandardScaler()
X_scaled=scaler.fit_transform(X)

model=KMeans(
    k=5,
    max_iterations=100
)

model.fit(X_scaled)

labels=model.labels

data=data.loc[X.index]
data["Cluster"]=labels

print(data.head())

new_customer=np.array([[50,70]])

new_customer_scaled=scaler.transform(
    new_customer
)

print(
    "New Customer Cluster:",
    model.predict(new_customer_scaled)[0]
)

print(
    "Inertia:",
    model.inertia(X_scaled)
)

plt.figure(figsize=(8,6))

plt.scatter(
    X_scaled[:,0],
    X_scaled[:,1],
    c=labels
)

plt.scatter(
    model.centroids[:,0],
    model.centroids[:,1],
    marker="X",
    s=200
)

plt.xlabel("Annual Income (scaled)")
plt.ylabel("Spending Score (scaled)")
plt.title("K-Means Customer Segmentation")
plt.grid(True)
plt.savefig("images/clusters.png")
plt.show()