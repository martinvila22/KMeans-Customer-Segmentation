import time
import pandas as pd

from sequential_kmeans import SequentialKMeans
from parallel_kmeans import ParallelKMeans
from visualization import plot_elbow


def benchmark_models(X_scaled, n_clusters=4, max_iterations=100, n_jobs=None):
    """
    Runs both sequential and parallel K-Means and compares execution time.
    """

    results = []

    # Sequential K-Means
    start_time = time.perf_counter()

    sequential_model = SequentialKMeans(
        n_clusters=n_clusters,
        max_iterations=max_iterations,
        random_state=42
    )

    sequential_model.fit(X_scaled)

    sequential_time = time.perf_counter() - start_time

    results.append({
        "Model": "Sequential K-Means",
        "Clusters": n_clusters,
        "Iterations": sequential_model.n_iterations_,
        "Inertia": round(sequential_model.inertia_, 4),
        "Execution Time Seconds": round(sequential_time, 6)
    })

    # Parallel K-Means
    start_time = time.perf_counter()

    parallel_model = ParallelKMeans(
        n_clusters=n_clusters,
        max_iterations=max_iterations,
        random_state=42,
        n_jobs=n_jobs
    )

    parallel_model.fit(X_scaled)

    parallel_time = time.perf_counter() - start_time

    results.append({
        "Model": "Parallel K-Means",
        "Clusters": n_clusters,
        "Iterations": parallel_model.n_iterations_,
        "Inertia": round(parallel_model.inertia_, 4),
        "Execution Time Seconds": round(parallel_time, 6)
    })

    benchmark_df = pd.DataFrame(results)

    return sequential_model, parallel_model, benchmark_df


def run_elbow_method(X_scaled, k_min=2, k_max=10, output_path="elbow_method.png"):
    """
    Runs K-Means with different k values.

    This helps us decide a reasonable number of clusters.
    """

    k_values = list(range(k_min, k_max + 1))
    inertia_values = []

    for k in k_values:
        model = SequentialKMeans(
            n_clusters=k,
            max_iterations=100,
            random_state=42
        )

        model.fit(X_scaled)
        inertia_values.append(model.inertia_)

    elbow_df = pd.DataFrame({
        "k": k_values,
        "inertia": inertia_values
    })

    plot_elbow(k_values, inertia_values, output_path=output_path)

    return elbow_df