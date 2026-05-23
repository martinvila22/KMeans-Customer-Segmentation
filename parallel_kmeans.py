import numpy as np
from multiprocessing import Pool, cpu_count


def assign_chunk(args):

    X_chunk, centroids = args
    labels = []

    for point in X_chunk:
        distances = np.sqrt(np.sum((centroids - point) ** 2, axis=1))
        closest_cluster = np.argmin(distances)
        labels.append(closest_cluster)

    return np.array(labels)


class ParallelKMeans:

    def __init__(self, n_clusters=4, max_iterations=100, tolerance=1e-4, random_state=42, n_jobs=None):
        self.n_clusters = n_clusters
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.random_state = random_state
        self.n_jobs = n_jobs if n_jobs is not None else cpu_count()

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

        total = 0.0

        for i, point in enumerate(X):
            centroid = centroids[labels[i]]
            total += np.sum((point - centroid) ** 2)

        return total

    def _assign_clusters_parallel(self, X, centroids):


        n_jobs = min(self.n_jobs, len(X))
        chunks = np.array_split(X, n_jobs)

        with Pool(processes=n_jobs) as pool:
            chunk_labels = pool.map(assign_chunk, [(chunk, centroids) for chunk in chunks])

        labels = np.concatenate(chunk_labels)

        return labels

    def fit(self, X):


        X = np.array(X, dtype=float)

        centroids = self._initialize_centroids(X)

        n_jobs = min(self.n_jobs, len(X))
        chunks = np.array_split(X, n_jobs)

        with Pool(processes=n_jobs) as pool:
            for iteration in range(self.max_iterations):
                # Parallel assignment step
                chunk_labels = pool.map(
                    assign_chunk,
                    [(chunk, centroids) for chunk in chunks]
                )

                labels = np.concatenate(chunk_labels)

                # Sequential centroid update step
                new_centroids = self._update_centroids(X, labels)

                centroid_shift = np.linalg.norm(new_centroids - centroids)

                centroids = new_centroids
                self.n_iterations_ = iteration + 1

                if centroid_shift < self.tolerance:
                    break

            # Final label assignment using the final centroids
            chunk_labels = pool.map(
                assign_chunk,
                [(chunk, centroids) for chunk in chunks]
            )

            self.labels = np.concatenate(chunk_labels)

        self.centroids = centroids
        self.inertia_ = self._calculate_inertia(X, self.labels, self.centroids)

        return self

    def predict(self, X):


        if self.centroids is None:
            raise ValueError("Model has not been fitted yet.")

        X = np.array(X, dtype=float)

        return self._assign_clusters_parallel(X, self.centroids)