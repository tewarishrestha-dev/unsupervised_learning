import time
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans as SKKMeans

from model import KMeans

data=pd.read_csv("data/store_customers.csv")

X=data[["Annual Income (k$)","Spending Score (1-100)"]]

X=X.dropna()

scaler=StandardScaler()

X_scaled=scaler.fit_transform(X)

print("From Scratch KMeans")

start=time.perf_counter()

model=KMeans(
    k=5,
    max_iterations=100
)

model.fit(X_scaled)

scratch_time=time.perf_counter()-start

scratch_inertia=model.inertia(X_scaled)

print("Inertia:",scratch_inertia)
print("Time:",scratch_time)

print("\nScikit-Learn KMeans")

start=time.perf_counter()

sk_model=SKKMeans(
    n_clusters=5,
    random_state=42,
    n_init=10
)

sk_model.fit(X_scaled)

sk_time=time.perf_counter()-start

print("Inertia:",sk_model.inertia_)
print("Time:",sk_time)


plt.figure(figsize=(10,5))
plt.subplot(1,2,1)
plt.scatter(
    X_scaled[:,0],
    X_scaled[:,1],
    c=model.labels
)
plt.scatter(
    model.centroids[:,0],
    model.centroids[:,1],
    marker="X",
    s=200
)
plt.title("From Scratch")
plt.subplot(1,2,2)
plt.scatter(
    X_scaled[:,0],
    X_scaled[:,1],
    c=sk_model.labels_
)
plt.scatter(
    sk_model.cluster_centers_[:,0],
    sk_model.cluster_centers_[:,1],
    marker="X",
    s=200
)
plt.title("Sklearn")
plt.show()