import pandas as pd

#for reading the orders data
def read_orders(path):
    return pd.read_csv(path)

#for reading the tickets data
def read_tickets(path):
    return pd.read_csv(path)

#for auditing the data
def audit_orders(df):
    return {
        "shape": df.shape,
        "dtypes":df.dtypes.astype(str),
        "missing_values": df.isna().sum(),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_summary": df.describe().transpose()
    }

#code used to read the orders data and audit it, then save the audit report to a markdown file)

orders = read_orders('data/raw/orders.csv')
audit_orders= audit_orders(orders)
'''
pd.DataFrame([audit_orders["shape"]]).to_markdown("docs/data_audit.md", mode="w", index=False)
pd.DataFrame(audit_orders["dtypes"], columns=["dtypes"]).to_markdown("docs/data_audit.md", mode="a")
pd.DataFrame(audit_orders["missing_values"], columns=["missing_values"]).to_markdown("docs/data_audit.md", mode="a")
pd.DataFrame([audit_orders["duplicate_rows"]], columns=["duplicate_rows"]).to_markdown("docs/data_audit.md", mode="a")
audit_orders["numeric_summary"].to_markdown("docs/data_audit.md", mode="a")
'''
#write eda_findings.md file
#print(orders[["order_value_inr", "delivery_distance_km","actual_delivery_min","restaurant_rating"]].describe())

#detect outliers in order_value_inr, delivery_distance_km, actual_delivery_min, and restaurant_rating using IQR method
def detect_outliers(df, column):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    upper_limit = Q3 + 1.5 * IQR
    lower_limit = Q1 - 1.5 * IQR
    outliers = df[(df[column] < lower_limit) | (df[column] > upper_limit)]
    return outliers

outliers_order_value_inr = detect_outliers(orders, "order_value_inr")
outliers_delivery_distance_km = detect_outliers(orders, "delivery_distance_km")
outliers_actual_delivery_min = detect_outliers(orders, "actual_delivery_min")
outliers_restaurant_rating = detect_outliers(orders, "restaurant_rating")

#print(f"Number of outliers in order_value_inr: {outliers_order_value_inr.shape[0]}")
#print(f"Number of outliers in delivery_distance_km: {outliers_delivery_distance_km.shape[0]}")
#print(f"Number of outliers in actual_delivery_min: {outliers_actual_delivery_min.shape[0]}")
#print(f"Number of outliers in restaurant_rating: {outliers_restaurant_rating.shape[0]}")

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

def clean_orders(df):
    #drop duplicates
    new_df = df.drop_duplicates()
    #convet Order Date to datetime
    new_df["order_date"] = pd.to_datetime(new_df["order_date"],dayfirst=True)
    #fill missing values in restaurant_rating with the mean
    new_df["restaurant_rating"] = new_df["restaurant_rating"].fillna(new_df["restaurant_rating"].mean())
    #fill missing values in customer_age with median
    new_df["customer_age"] = new_df["customer_age"].fillna(new_df["customer_age"].median())
    #add a boolen column is_high_value_order which is True if order_value_inr is out of the IQR range, else False
    Q1 = new_df["order_value_inr"].quantile(0.25)
    Q3 = new_df["order_value_inr"].quantile(0.75)
    IQR = Q3 - Q1
    upper_limit = Q3 + 1.5 * IQR
    lower_limit = Q1 - 1.5 * IQR
    new_df["is_high_value_order"] = (new_df["order_value_inr"] > upper_limit) | (new_df["order_value_inr"] < lower_limit)
    return new_df

cleaned_orders = clean_orders(orders)
#save the cleaned orders data to a new csv file.
#running this again will overwrite the existing file, so be careful when running this code.
'''
cleaned_orders.to_csv(
    "data/processed/orders_clean.csv",
    index=False
)
'''