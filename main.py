import os

from preprocessing import load_and_preprocess_data
from preprocessing import summarize_clusters
from preprocessing import explain_clusters

from benchmark import benchmark_models
from benchmark import run_elbow_method

from visualization import plot_clusters
from visualization import plot_pca_clusters


def main():
    # Dataset path
    file_path = os.path.join("data", "customer_summary copy.csv")

    # Folder where all output files will be saved
    answers_folder = "answers"
    os.makedirs(answers_folder, exist_ok=True)

    # Main settings
    n_clusters = 4
    max_iterations = 100

    # None means use all available CPU cores
    n_jobs = None

    print("=" * 70)
    print("ONLINE RETAIL CUSTOMER SEGMENTATION USING K-MEANS")
    print("=" * 70)

    # 1. Load and preprocess data
    print("\nLoading and preprocessing dataset...")

    df, X_scaled, feature_columns, scaler = load_and_preprocess_data(file_path)

    print("Dataset loaded successfully.")
    print(f"Number of customers used: {len(df)}")
    print(f"Features used for clustering: {feature_columns}")

    # 2. Run elbow method
    print("\nRunning elbow method...")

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

    # 3. Run sequential and parallel K-Means
    print("\nRunning sequential and parallel K-Means...")

    sequential_model, parallel_model, benchmark_df = benchmark_models(
        X_scaled,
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

    # 4. Use sequential model labels for the final business interpretation
    labels = sequential_model.labels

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

    # 5. Create visualizations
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