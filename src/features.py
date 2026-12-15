# build new features
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder


def build_features(df):
    """Build engineered features from cleaned orders."""
    new_df = df.copy()

    # Date-time features
    order_dt = pd.to_datetime(df["order_date"])
    new_df["order_month"] = order_dt.dt.month
    new_df["order_dayofweek"] = order_dt.dt.day_of_week
    new_df["is_weekend"] = order_dt.dt.day_of_week >= 5

    # Derived numeric features
    new_df["delay_min"] = df["actual_delivery_min"] - df["promised_eta_min"]
    new_df["delay_ratio"] = new_df["delay_min"] / df["promised_eta_min"]
    new_df["value_per_item"] = df["order_value_inr"] / df["items_count"]

    # Binned distance feature covering the full delivery_distance_km range
    new_df["distance_band"] = pd.cut(
        df["delivery_distance_km"],
        bins=[0, 3, 6, 9, float("inf")],
        labels=["near", "medium", "far", "very_far"],
        include_lowest=True,
    )

    # Ordinal encoding preserving Basic < Silver < Gold
    encoder = OrdinalEncoder(categories=[["Basic", "Silver", "Gold"]], dtype=int)
    new_df["membership_level_code"] = encoder.fit_transform(df[["membership_level"]])

    # One-hot encoding for nominal columns
    new_df = pd.get_dummies(
        new_df,
        columns=["city_tier", "cuisine_category", "payment_mode", "weather"],
    )

    return new_df


if __name__ == "__main__":
    cleaned_orders = pd.read_csv("data/processed/orders_clean.csv")
    features_df = build_features(cleaned_orders)
    features_df.to_csv("data/processed/orders_features.csv", index=False)