import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


def plot_clusters(df, output_path="clusters_monetary_recency.png"):

    plt.figure(figsize=(10, 6))

    scatter = plt.scatter(
        df["Monetary"],
        df["Recency"],
        c=df["Cluster"],
        alpha=0.7
    )

    plt.xlabel("Monetary Value / Total Spent")
    plt.ylabel("Recency / Days Since Last Purchase")
    plt.title("Customer Segments: Monetary Value vs Recency")
    plt.colorbar(scatter, label="Cluster")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_pca_clusters(X_scaled, labels, output_path="clusters_pca.png"):

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    plt.figure(figsize=(10, 6))

    scatter = plt.scatter(
        X_pca[:, 0],
        X_pca[:, 1],
        c=labels,
        alpha=0.7
    )

    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")
    plt.title("Customer Segments Visualized with PCA")
    plt.colorbar(scatter, label="Cluster")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_elbow(k_values, inertia_values, output_path="elbow_method.png"):

    plt.figure(figsize=(10, 6))

    plt.plot(k_values, inertia_values, marker="o")

    plt.xlabel("Number of Clusters, k")
    plt.ylabel("Inertia")
    plt.title("Elbow Method for Choosing k")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()