import pandas as pd
from sklearn.preprocessing import StandardScaler


def load_and_preprocess_data(file_path):

    df = pd.read_csv(file_path)

    df = df.dropna(subset=["CustomerID"]).copy()

    df["last_purchase"] = pd.to_datetime(df["last_purchase"], errors="coerce")
    df["first_purchase"] = pd.to_datetime(df["first_purchase"], errors="coerce")

    df = df.dropna(subset=["last_purchase", "first_purchase"]).copy()

    reference_date = df["last_purchase"].max() + pd.Timedelta(days=1)

    df["Recency"] = (reference_date - df["last_purchase"]).dt.days
    df["Frequency"] = df["total_orders"]
    df["Monetary"] = df["total_spent"]
    df["Quantity"] = df["total_quantity"]

    feature_columns = ["Recency", "Frequency", "Monetary", "Quantity"]

    for col in feature_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=feature_columns).copy()

    df = df[
        (df["Recency"] >= 0) &
        (df["Frequency"] >= 0) &
        (df["Monetary"] >= 0) &
        (df["Quantity"] >= 0)
    ].copy()

    features = df[feature_columns]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features)

    return df, X_scaled, feature_columns, scaler


def summarize_clusters(df, labels):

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