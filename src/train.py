import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.get_dummies(pd.read_csv("data/processed/orders_model.csv"), columns=["segment"], dtype=int)
X = df.drop(columns=["refund_requested"]).select_dtypes(include=["number", "bool"])
y = df["refund_requested"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("Train counts:\n", y_train.value_counts())
print("Test counts:\n", y_test.value_counts())
print("Baseline accuracy (always no refund):", (y_test == 0).mean())

model = make_pipeline(StandardScaler(), LogisticRegression(random_state=42, max_iter=1000))
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

cm = pd.DataFrame(
    confusion_matrix(y_test, y_pred),
    index=["Actual 0", "Actual 1"],
    columns=["Pred 0", "Pred 1"],
)
print("\nConfusion Matrix:\n" + cm.to_markdown())
print(f"\nPrecision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
print(f"F1:        {f1_score(y_test, y_pred):.4f}")
print(f"ROC AUC:   {roc_auc_score(y_test, y_prob):.4f}")
