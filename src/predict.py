import sys
from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import build_features 

# Cheapest test-set threshold for Tuned XGBoost (INR 15/FP + INR 120/FN = INR 6555)
RISK_THRESHOLD = 0.2

MODELS_DIR = ROOT / "models"
DATA_PATH = ROOT / "data" / "processed" / "orders_model.csv"
SEGMENTS_PATH = ROOT / "data" / "processed" / "customer_segments.csv"

MODEL_VERSIONS = {
    "v1": MODELS_DIR / "model_v1.pkl",
    "v2": MODELS_DIR / "model_v2.pkl",
}


def load_model(version="v2"):
    """Load a versioned model artifact ('v1' or 'v2') using joblib."""
    key = str(version).strip().lower()
    if key in ("1", "v1", "model_v1.pkl"):
        key = "v1"
    elif key in ("2", "v2", "model_v2.pkl"):
        key = "v2"
    if key not in MODEL_VERSIONS:
        raise ValueError(f"Unsupported model version '{version}'. Expected 'v1' or 'v2'.")
    return joblib.load(MODEL_VERSIONS[key])


def _prepare_features(orders_df, feature_columns):
    """Build Part A features, look up customer segment, and align model columns."""
    clean_df = orders_df.drop(columns=["refund_requested"], errors="ignore").copy()
    feat_df = build_features(clean_df)

    segments_df = pd.read_csv(SEGMENTS_PATH)[["customer_id", "segment"]]
    feat_df = feat_df.merge(segments_df, on="customer_id", how="left")
    feat_df["segment"] = feat_df["segment"].astype("Int64")
    feat_df = pd.get_dummies(feat_df, columns=["segment"], dtype=int)

    X = feat_df.reindex(columns=list(feature_columns), fill_value=0)
    bool_cols = X.select_dtypes(include=["bool"]).columns
    if len(bool_cols) > 0:
        X[bool_cols] = X[bool_cols].astype(int)
    return X.fillna(0)


def predict_one(order_dict, version="v2"):
    """Return refund risk probability for a single cleaned order dictionary."""
    model = load_model(version)
    X_row = _prepare_features(pd.DataFrame([order_dict]), model.feature_names_in_)
    return float(model.predict_proba(X_row)[0, 1])


def predict_batch(input_csv, output_csv, version="v2"):
    """Predict refund risk probabilities for a CSV of cleaned orders and save results."""
    model = load_model(version)
    orders_df = pd.read_csv(input_csv)
    X_batch = _prepare_features(orders_df, model.feature_names_in_)

    probs = model.predict_proba(X_batch)[:, 1]
    out_df = orders_df.copy()
    out_df["risk_probability"] = probs.round(4)
    out_df["predicted_risk"] = (probs >= RISK_THRESHOLD).astype(int)

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)
    return out_df


def run_fairness_check():
    """Load saved champion model and run test-set fairness check across city_tier."""
    champion = load_model("v2")

    df = pd.get_dummies(pd.read_csv(DATA_PATH), columns=["segment"], dtype=int)
    X = df.drop(columns=["refund_requested"]).select_dtypes(include=["number", "bool"])
    y = df["refund_requested"]
    _, x_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    y_prob = champion.predict_proba(x_test)[:, 1]
    y_pred_risk = (y_prob >= RISK_THRESHOLD).astype(int)

    fairness_rows = []
    for group_name, mask in [("Metro", x_test["city_tier_Metro"] == 1), ("Tier-2", x_test["city_tier_Tier-2"] == 1)]:
        y_true_g = y_test[mask]
        y_pred_g = y_pred_risk[mask]
        fairness_rows.append({
            "city_tier": group_name,
            "Test N": int(mask.sum()),
            "Positive Count": int(y_true_g.sum()),
            "Predicted Risky Share": round(float(y_pred_g.mean()), 4),
            "Recall": round(recall_score(y_true_g, y_pred_g), 4),
            "Precision": round(precision_score(y_true_g, y_pred_g), 4),
        })

    fairness_df = pd.DataFrame(fairness_rows)
    print(f"Fairness check at RISK_THRESHOLD = {RISK_THRESHOLD}:")
    print(fairness_df.to_markdown(index=False))
    for metric in ["Predicted Risky Share", "Recall", "Precision"]:
        gap = abs(fairness_rows[0][metric] - fairness_rows[1][metric])
        print(f"Absolute {metric} gap: {gap:.4f}")


if __name__ == "__main__":
    run_fairness_check()


# this code benchmark 100 predict_one calls vs 1 predict_batch call over all 4,000 orders
'''
import tempfile
import time

clean_path = ROOT / "data" / "processed" / "orders_clean.csv"
records = pd.read_csv(clean_path).head(100).to_dict(orient="records")

t0 = time.perf_counter()
for rec in records:
    predict_one(rec)
one_total_ms = (time.perf_counter() - t0) * 1000
one_avg_ms = one_total_ms / len(records)

with tempfile.TemporaryDirectory() as tmp:
    t1 = time.perf_counter()
    batch_df = predict_batch(clean_path, Path(tmp) / "batch_preds.csv")
    batch_total_ms = (time.perf_counter() - t1) * 1000
batch_per_order_ms = batch_total_ms / len(batch_df)

table_df = pd.DataFrame([
    {"Mode": "Real-time (`predict_one`)", "Orders Scored": len(records), "Total Time (ms)": round(one_total_ms, 2), "Per-Order Time (ms)": round(one_avg_ms, 2)},
    {"Mode": "Batch (`predict_batch`)", "Orders Scored": len(batch_df), "Total Time (ms)": round(batch_total_ms, 2), "Per-Order Time (ms)": round(batch_per_order_ms, 4)},
])
print(table_df.to_markdown(index=False))
'''
