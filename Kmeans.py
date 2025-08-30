from sklearn.cluster import KMeans
import numpy as np

# Example data: [natural_light, occupancy]
# 0-10 scale for both
data = np.array([
    [9, 1], [8, 2], [10, 1], # High natural light, low occupancy
    [2, 8], [3, 7], [1, 9],  # Low natural light, high occupancy
    [5, 5], [6, 4], [4, 6]   # Medium conditions
])

# Create a KMeans model with 3 clusters
kmeans = KMeans(n_clusters=3, random_state=0)
kmeans.fit(data)

# Get the cluster labels for each data point
labels = kmeans.labels_
print("Cluster labels:", labels)
# Example output: Cluster labels: [1 1 1 0 0 0 2 2 2]