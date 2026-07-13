# K-Means Clustering From Scratch

This project implements the K-Means clustering algorithm from scratch using Python and NumPy.

K-Means divides data into K clusters by minimizing the distance between data points and their cluster centroids.

The objective function is:

\[
J=\sum_{k=1}^{K}\sum_{x_i \in C_k} ||x_i-\mu_k||^2
\]

where:

- \(C_k\) is the k-th cluster
- \(\mu_k\) is the centroid of the cluster
- \(||x_i-\mu_k||^2\) represents the squared Euclidean distance


## Algorithm Steps

1. Initialize K random centroids.
2. Assign each point to the nearest centroid:

\[
cluster = argmin(||x_i-\mu_k||)
\]

3. Update centroids by calculating the mean of points in each cluster:

\[
\mu_k=\frac{1}{|C_k|}\sum x_i
\]

4. Repeat until centroids stop changing.


## Dataset

The model is tested on a customer segmentation dataset containing:

- Annual Income
- Spending Score


Features are standardized before clustering because distance calculation depends on feature scale.


## Model Evaluation

The project includes:

- Inertia (WCSS)

\[
WCSS=\sum ||x_i-\mu_k||^2
\]

- Elbow Method for selecting K
- Silhouette Score for measuring cluster separation


## Results

### Cluster Visualization

![Clusters](images/clusters.png)


### Elbow Method

![Elbow](images/elbow.png)


### Silhouette Score

![Silhouette](images/silhouette.png)


## Requirements
