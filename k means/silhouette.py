import numpy as np

def euclidean_distance(x1,x2):
    return np.sqrt(
        np.sum((x1-x2)**2)
    )

def silhouette_score(X,labels):

    n=len(X)
    scores=[]
    
    for i in range(n):
        point=X[i]
        current_cluster=labels[i]

        # Points in same cluster

        same_cluster=[]
        for j in range(n):
            if labels[j]==current_cluster and i!=j:
                same_cluster.append(j)

        # a(i)

        if len(same_cluster)==0:
            a=0
        else:
            distance_sum=0
            for j in same_cluster:
                distance_sum += euclidean_distance(
                    point,
                    X[j]
                )
            a=distance_sum/len(same_cluster)

        # b(i)

        cluster_distances=[]
        unique_clusters=np.unique(labels)

        for cluster in unique_clusters:
            if cluster==current_cluster:
                continue
            other_points=[]
            for j in range(n):
                if labels[j]==cluster:
                    other_points.append(j)
            distance_sum=0
            for j in other_points:
                distance_sum += euclidean_distance(
                    point,
                    X[j]
                )
            average_distance=distance_sum/len(other_points)
            cluster_distances.append(
                average_distance
            )
        b=min(cluster_distances)

        # silhouette value

        score=(b-a)/max(a,b)
        scores.append(score)

    return np.mean(scores)