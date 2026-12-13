import pandas as pd

#for reading the orders data
def read_orders(path):
    return pd.read_csv(path)

#for reading the tickets data
def read_tickets(path):
    return pd.read_csv(path)

#for auditing the data
def audit_orders(df):
    return pd.DataFrame({
        "shape": [df.shape],
        "dtypes": [df.dtypes],
        "missing_values": [df.isna().sum()],
        "duplicate_rows": [df.duplicated().sum()],
        "numeric_summary": [df.describe()],
    })

#code used to read the orders data and audit it, then save the audit report to a markdown file
orders = read_orders('data/raw/orders.csv')
audit_orders(orders).to_markdown("docs/data_audit.md", index=False)

#write eda_findings.md file
#print(orders[["order_value_inr", "delivery_distance_km","actual_delivery_min","restaurant_rating"]].describe())

#detect outliers in order_value_inr, delivery_distance_km, actual_delivery_min, and restaurant_rating using IQR method
def detect_outliers(df, column):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    outliers = df[(df[column] < (Q1 - 1.5 * IQR)) | (df[column] > (Q3 + 1.5 * IQR))]
    return outliers

outliers1 = detect_outliers(orders, "order_value_inr")
outliers2 = detect_outliers(orders, "delivery_distance_km")
outliers3 = detect_outliers(orders, "actual_delivery_min")
outliers4 = detect_outliers(orders, "restaurant_rating")

#print(f"Number of outliers in order_value_inr: {outliers1.shape[0]}")
#print(f"Number of outliers in delivery_distance_km: {outliers2.shape[0]}")
#print(f"Number of outliers in actual_delivery_min: {outliers3.shape[0]}")
#print(f"Number of outliers in restaurant_rating: {outliers4.shape[0]}")

#correlation between order_value_inr, delivery_distance_km, actual_delivery_min, and restaurant_rating
#print(orders[["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]].corr()) 

#code to get refund statistics based on a given column
def get_refund_stats(column):
    refund_stats = orders.groupby(column)["refund_requested"].agg(["sum", "count"])
    refund_stats["refund_percentage"] = (refund_stats["sum"] / refund_stats["count"]) * 100
    return refund_stats[["refund_percentage"]].sort_values(by="refund_percentage", ascending=False)

#print(get_refund_stats("city_tier"))
#print(get_refund_stats("payment_mode"))
#print(get_refund_stats("weather"))