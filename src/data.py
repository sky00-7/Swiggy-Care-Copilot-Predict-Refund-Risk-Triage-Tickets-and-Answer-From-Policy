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
#orders = read_orders('data/raw/orders.csv')
#audit_orders(orders).to_markdown("docs/data_audit.md", index=False)