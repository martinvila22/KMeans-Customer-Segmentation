import numpy as np


class SequentialKMeans:
    """
    Sequential implementation of the K-Means clustering algorithm.

    Algorithm steps:
    1. Choose initial centroids randomly.
    2. Assign each point to the nearest centroid.
    3. Update each centroid using the mean of its assigned points.
    4. Repeat until convergence or until max_iterations is reached.
    """

    def __init__(self, n_clusters=4, max_iterations=100, tolerance=1e-4, random_state=42):
        self.n_clusters = n_clusters
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.random_state = random_state

        self.centroids = None
        self.labels = None
        self.inertia_ = None
        self.n_iterations_ = 0

    def _initialize_centroids(self, X):
        np.random.seed(self.random_state)

        if self.n_clusters > len(X):
            raise ValueError("Number of clusters cannot be greater than number of data points.")

        random_indices = np.random.choice(len(X), self.n_clusters, replace=False)
        centroids = X[random_indices].copy()

        return centroids

    def _euclidean_distance(self, point, centroid):
        return np.sqrt(np.sum((point - centroid) ** 2))

    def _assign_clusters(self, X, centroids):
        labels = []

        for point in X:
            distances = []

            for centroid in centroids:
                distance = self._euclidean_distance(point, centroid)
                distances.append(distance)

            closest_cluster = np.argmin(distances)
            labels.append(closest_cluster)

        return np.array(labels)

    def _update_centroids(self, X, labels):
        new_centroids = []

        for cluster_id in range(self.n_clusters):
            cluster_points = X[labels == cluster_id]

            # If a cluster becomes empty, choose a random point as its new centroid
            if len(cluster_points) == 0:
                random_index = np.random.choice(len(X))
                new_centroids.append(X[random_index])
            else:
                new_centroids.append(cluster_points.mean(axis=0))

        return np.array(new_centroids)

    def _calculate_inertia(self, X, labels, centroids):
        """
        Inertia is the sum of squared distances from each point to its assigned centroid.
        Lower inertia usually means tighter clusters.
        """

        total = 0.0

        for i, point in enumerate(X):
            centroid = centroids[labels[i]]
            total += np.sum((point - centroid) ** 2)

        return total

    def fit(self, X):
        X = np.array(X, dtype=float)

        centroids = self._initialize_centroids(X)

        for iteration in range(self.max_iterations):
            labels = self._assign_clusters(X, centroids)
            new_centroids = self._update_centroids(X, labels)

            centroid_shift = np.linalg.norm(new_centroids - centroids)

            centroids = new_centroids
            self.n_iterations_ = iteration + 1

            if centroid_shift < self.tolerance:
                break

        self.centroids = centroids
        self.labels = self._assign_clusters(X, centroids)
        self.inertia_ = self._calculate_inertia(X, self.labels, self.centroids)

        return self

    def predict(self, X):
        if self.centroids is None:
            raise ValueError("Model has not been fitted yet.")

        X = np.array(X, dtype=float)
        return self._assign_clusters(X, self.centroids)