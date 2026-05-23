import os
import numpy as np

from preprocessing import load_and_preprocess_data
from preprocessing import summarize_clusters
from preprocessing import explain_clusters

from benchmark import benchmark_models
from benchmark import run_elbow_method

from visualization import plot_clusters
from visualization import plot_pca_clusters

from sequential_kmeans import SequentialKMeans


def main():
    file_path = os.path.join("data", "customer_summary copy.csv")

    answers_folder = "answers"
    os.makedirs(answers_folder, exist_ok=True)

    n_clusters = 4
    max_iterations = 100

    n_jobs = 4

    print("=" * 70)
    print("ONLINE RETAIL CUSTOMER SEGMENTATION USING K-MEANS")
    print("=" * 70)

    print("\nLoading and preprocessing dataset...")

    df, X_scaled, feature_columns, scaler = load_and_preprocess_data(file_path)

    print("Dataset loaded successfully.")
    print(f"Number of real customers used: {len(df)}")
    print(f"Features used for clustering: {feature_columns}")

    X_benchmark = np.tile(X_scaled, (100, 1))

    print("\nBenchmark dataset created.")
    print(f"Original dataset size: {len(X_scaled)} rows")
    print(f"Benchmark dataset size: {len(X_benchmark)} rows")

    print("\nRunning elbow method on the real dataset...")

    elbow_df = run_elbow_method(
        X_scaled,
        k_min=2,
        k_max=10,
        output_path=os.path.join(answers_folder, "elbow_method.png")
    )

    elbow_df.to_csv(
        os.path.join(answers_folder, "elbow_results.csv"),
        index=False
    )

    print("Elbow results saved to answers/elbow_results.csv")
    print("Elbow chart saved to answers/elbow_method.png")

    print("\nRunning sequential and parallel K-Means benchmark...")
    print("Note: The benchmark uses an expanded dataset to better test parallel performance.")

    sequential_benchmark_model, parallel_benchmark_model, benchmark_df = benchmark_models(
        X_benchmark,
        n_clusters=n_clusters,
        max_iterations=max_iterations,
        n_jobs=n_jobs
    )

    benchmark_df.to_csv(
        os.path.join(answers_folder, "benchmark_results.csv"),
        index=False
    )

    print("\nBenchmark Results:")
    print(benchmark_df.to_string(index=False))

    print("\nBenchmark results saved to answers/benchmark_results.csv")

    print("\nRunning final customer segmentation on the original dataset...")

    final_model = SequentialKMeans(
        n_clusters=n_clusters,
        max_iterations=max_iterations,
        random_state=42
    )

    final_model.fit(X_scaled)

    labels = final_model.labels

    result_df, cluster_summary = summarize_clusters(df, labels)

    explanations = explain_clusters(cluster_summary)

    result_df.to_csv(
        os.path.join(answers_folder, "customer_clusters.csv"),
        index=False
    )

    cluster_summary.to_csv(
        os.path.join(answers_folder, "cluster_summary.csv")
    )

    print("\nCluster Summary:")
    print(cluster_summary)

    print("\nCluster Explanations:")
    for cluster_id, explanation in explanations.items():
        print(f"Cluster {cluster_id}: {explanation}")

    print("\nCustomer cluster results saved to answers/customer_clusters.csv")
    print("Cluster summary saved to answers/cluster_summary.csv")

    print("\nCreating visualizations...")

    plot_clusters(
        result_df,
        output_path=os.path.join(answers_folder, "clusters_monetary_recency.png")
    )

    plot_pca_clusters(
        X_scaled,
        labels,
        output_path=os.path.join(answers_folder, "clusters_pca.png")
    )

    print("Visualization saved to answers/clusters_monetary_recency.png")
    print("Visualization saved to answers/clusters_pca.png")

    print("\nProject completed successfully.")


if __name__ == "__main__":
    main()