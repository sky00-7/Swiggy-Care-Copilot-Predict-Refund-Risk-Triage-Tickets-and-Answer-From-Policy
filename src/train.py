import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.get_dummies(pd.read_csv("data/processed/orders_model.csv"), columns=["segment"], dtype=int)
X = df.drop(columns=["refund_requested"])
y = df["refund_requested"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("Train counts:\n", y_train.value_counts())
print("Test counts:\n", y_test.value_counts())
print(y_train.mean())
print(y_test.mean())
