from pathlib import Path

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]

# build a customer table with one row per customer_id and the three clustering features
def build_customer_table(orders_df):
    """Return one row per customer_id with the three clustering features."""
    return orders_df.drop_duplicates("customer_id")[["customer_id"] + FEATURES].reset_index(drop=True)

# evaluate K-Means clustering for a range of K values and return a DataFrame with inertia and silhouette scores
def evaluate_k_range(X_scaled, k_values=range(2, 7)):
    """Run K-Means for each K and record inertia and silhouette score."""
    rows = []
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=42).fit(X_scaled)
        rows.append({
            "K": k,
            "inertia": round(model.inertia_, 2),
            "silhouette_score": round(silhouette_score(X_scaled, model.labels_), 4),
        })
    return pd.DataFrame(rows)

#name segments based on feature means
def name_segments(profile):
    """Assign short business names from each segment's feature means."""
    names = {
        profile.loc[profile["orders_last_90d_mean"].idxmax(), "segment"]: "Loyal Frequent Regulars",
        profile.loc[profile["avg_order_value_inr_mean"].idxmax(), "segment"]: "High-Value Spenders",
        profile.loc[profile["customer_tenure_days_mean"].idxmin(), "segment"]: "New & Casual Buyers",
    }
    return profile["segment"].map(lambda s: names.get(s, f"Segment {s}"))

# build a profile table with customer counts, feature means, and order-level refund rate per segment
def build_profile_table(customers_df, orders_model_df):
    """Summarize customer counts, feature means, and order-level refund rate per segment."""
    profile = customers_df.groupby("segment", as_index=False).agg(
        customers=("customer_id", "count"),
        orders_last_90d_mean=("orders_last_90d", "mean"),
        avg_order_value_inr_mean=("avg_order_value_inr", "mean"),
        customer_tenure_days_mean=("customer_tenure_days", "mean"),
    )
    refunds = orders_model_df.groupby("segment", as_index=False)["refund_requested"].mean()
    profile = profile.merge(refunds.rename(columns={"refund_requested": "order_refund_rate"}), on="segment")
    profile.insert(1, "business_name", name_segments(profile))
    return profile.round({
        "orders_last_90d_mean": 2,
        "avg_order_value_inr_mean": 2,
        "customer_tenure_days_mean": 2,
        "order_refund_rate": 4,
    })

if __name__ == "__main__":
    orders_df = pd.read_csv("data/processed/orders_features.csv")
    customers_df = build_customer_table(orders_df)

    X_scaled = StandardScaler().fit_transform(customers_df[FEATURES])
    metrics_df = evaluate_k_range(X_scaled)
    best_k = int(metrics_df.loc[metrics_df["silhouette_score"].idxmax(), "K"])

    pipeline = make_pipeline(StandardScaler(), KMeans(n_clusters=best_k, random_state=42))
    customers_df["segment"] = pipeline.fit_predict(customers_df[FEATURES])

    customer_segments = customers_df[["customer_id", "segment"]]
    orders_model = orders_df.merge(customer_segments, on="customer_id", how="left")
    profile_df = build_profile_table(customers_df, orders_model)

    customer_segments.to_csv("data/processed/customer_segments.csv", index=False)
    orders_model.to_csv("data/processed/orders_model.csv", index=False)

    segmenter_path = Path(__file__).resolve().parent.parent / "models" / "segmenter.pkl"
    segmenter_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, segmenter_path)

    # To generate a markdown report.
    #metrics_df.to_markdown("docs/modelling_report.md", mode="w", index=False)
    #profile_df.to_markdown("docs/modelling_report.md", mode="a", index=False)