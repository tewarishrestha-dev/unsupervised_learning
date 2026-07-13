import numpy as np

class KMeans:
    def __init__(self,k=3,max_iterations=100,random_state=42):
        self.k=k
        self.max_iterations=max_iterations
        self.random_state=random_state
        self.centroids=None
        self.labels=None

    def initialize_centroids(self,X):
        np.random.seed(self.random_state)
        indices=np.random.choice(X.shape[0],self.k,replace=False)
        self.centroids=X[indices]

    def euclidean_distance(self,x1,x2):
        return np.sqrt(np.sum((x1-x2)**2))

    def assign_clusters(self,X):
        labels=[]
        for point in X:
            distances=[]
            for centroid in self.centroids:
                distance=self.euclidean_distance(point,centroid)
                distances.append(distance)
            cluster=np.argmin(distances)
            labels.append(cluster)
        return np.array(labels)

    def update_centroids(self,X,labels):
        new_centroids=[]
        for cluster in range(self.k):
            points=X[labels==cluster]
            if len(points)==0:
                centroid=self.centroids[cluster]
            else:
                centroid=np.mean(points,axis=0)
            new_centroids.append(centroid)
        self.centroids=np.array(new_centroids)

    def fit(self,X):
        self.initialize_centroids(X)
        for i in range(self.max_iterations):
            labels=self.assign_clusters(X)
            old_centroids=self.centroids.copy()
            self.update_centroids(X,labels)
            if np.isnan(self.centroids).any():
                raise ValueError("Centroid became NaN")
            if np.allclose(old_centroids,self.centroids):
                break
        self.labels=labels

    def predict(self,X):
        labels=[]
        for point in X:
            distances=[]
            for centroid in self.centroids:
                distance=self.euclidean_distance(point,centroid)
                distances.append(distance)
            cluster=np.argmin(distances)
            labels.append(cluster)
        return np.array(labels)

    def inertia(self,X):
        total_distance=0
        for point,label in zip(X,self.labels):
            centroid=self.centroids[label]
            distance=self.euclidean_distance(point,centroid)
            total_distance+=distance**2
        return total_distance