import pandas as pd
from sklearn.preprocessing import StandardScaler


def load_and_preprocess_data(file_path):
    """
    Loads the customer summary CSV and prepares it for K-Means clustering.

    Original columns:
    - CustomerID
    - total_orders
    - total_quantity
    - total_spent
    - last_purchase
    - first_purchase

    Created features:
    - Recency: days since last purchase
    - Frequency: total number of orders
    - Monetary: total amount spent
    - Quantity: total quantity bought
    """

    df = pd.read_csv(file_path)

    # Remove rows without CustomerID because they are not real customers
    df = df.dropna(subset=["CustomerID"]).copy()

    # Convert date columns
    df["last_purchase"] = pd.to_datetime(df["last_purchase"], errors="coerce")
    df["first_purchase"] = pd.to_datetime(df["first_purchase"], errors="coerce")

    # Remove rows with invalid dates
    df = df.dropna(subset=["last_purchase", "first_purchase"]).copy()

    # Reference date: one day after the latest purchase in the dataset
    reference_date = df["last_purchase"].max() + pd.Timedelta(days=1)

    # Create customer behavior features
    df["Recency"] = (reference_date - df["last_purchase"]).dt.days
    df["Frequency"] = df["total_orders"]
    df["Monetary"] = df["total_spent"]
    df["Quantity"] = df["total_quantity"]

    feature_columns = ["Recency", "Frequency", "Monetary", "Quantity"]

    # Make sure all feature values are numeric
    for col in feature_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Remove rows with invalid feature values
    df = df.dropna(subset=feature_columns).copy()

    # Remove impossible negative values
    df = df[
        (df["Recency"] >= 0) &
        (df["Frequency"] >= 0) &
        (df["Monetary"] >= 0) &
        (df["Quantity"] >= 0)
    ].copy()

    features = df[feature_columns]

    # Scaling is necessary because K-Means is distance-based.
    # Without scaling, large values like Monetary dominate the clustering.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features)

    return df, X_scaled, feature_columns, scaler


def summarize_clusters(df, labels):
    """
    Adds cluster labels to the dataframe and creates a summary table.
    """

    result_df = df.copy()
    result_df["Cluster"] = labels

    cluster_summary = result_df.groupby("Cluster").agg(
        Number_of_Customers=("CustomerID", "count"),
        Avg_Recency=("Recency", "mean"),
        Avg_Frequency=("Frequency", "mean"),
        Avg_Monetary=("Monetary", "mean"),
        Avg_Quantity=("Quantity", "mean")
    ).round(2)

    return result_df, cluster_summary


def explain_clusters(cluster_summary):
    """
    Gives a simple business explanation for each cluster.

    Important:
    - Low Recency is good because it means the customer bought recently.
    - High Recency means the customer has not bought for a long time.
    """

    explanations = {}

    recency_median = cluster_summary["Avg_Recency"].median()
    frequency_median = cluster_summary["Avg_Frequency"].median()
    monetary_median = cluster_summary["Avg_Monetary"].median()
    quantity_median = cluster_summary["Avg_Quantity"].median()

    for cluster_id, row in cluster_summary.iterrows():
        recency = row["Avg_Recency"]
        frequency = row["Avg_Frequency"]
        monetary = row["Avg_Monetary"]
        quantity = row["Avg_Quantity"]

        if recency <= recency_median and frequency >= frequency_median and monetary >= monetary_median:
            explanation = "Loyal high-value customers"

        elif recency > recency_median and frequency < frequency_median and monetary < monetary_median:
            explanation = "Inactive low-value customers"

        elif recency <= recency_median and frequency < frequency_median:
            explanation = "Recent occasional customers"

        elif quantity >= quantity_median and monetary >= monetary_median:
            explanation = "Bulk or high-spending customers"

        else:
            explanation = "Average customers"

        explanations[cluster_id] = explanation

    return explanations