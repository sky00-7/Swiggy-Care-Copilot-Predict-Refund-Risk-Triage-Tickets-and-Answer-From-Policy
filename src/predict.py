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
    out_df["risk_probability"] = probs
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
    # original default entrypoint preserved as comment:
    # run_fairness_check()
    import argparse
    import numpy as np

    parser = argparse.ArgumentParser()
    parser.add_argument("--all-groups", action="store_true", help="Run fairness audit across all 6 attributes.")
    parser.add_argument("--monitor", action="store_true", help="Run drift and fairness monitoring checks.")
    parser.add_argument("--fail-on-alert", action="store_true", help="Exit 1 if any monitoring alert fires.")
    args = parser.parse_args()

    if not args.all_groups and not args.monitor:
        run_fairness_check()
    else:
        full_df = pd.get_dummies(pd.read_csv(DATA_PATH), columns=["segment"], dtype=int)
        X = full_df.drop(columns=["refund_requested"]).select_dtypes(include=["number", "bool"])
        y = full_df["refund_requested"]
        x_tr, x_te, _, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        y_pred = pd.Series((load_model("v2").predict_proba(x_te)[:, 1] >= RISK_THRESHOLD).astype(int), index=x_te.index)
        groups = {
            "city_tier": x_te[[c for c in x_te if c.startswith("city_tier_")]].idxmax(axis=1).str.removeprefix("city_tier_"),
            "membership_level": x_te["membership_level_code"].map({0: "Basic", 1: "Silver", 2: "Gold"}),
            "payment_mode": x_te[[c for c in x_te if c.startswith("payment_mode_")]].idxmax(axis=1).str.removeprefix("payment_mode_"),
            "cuisine_category": x_te[[c for c in x_te if c.startswith("cuisine_category_")]].idxmax(axis=1).str.removeprefix("cuisine_category_"),
            "weather": x_te[[c for c in x_te if c.startswith("weather_")]].idxmax(axis=1).str.removeprefix("weather_"),
            "age_band": pd.cut(x_te["customer_age"], bins=[0, 29, 44, 120], labels=["18-29", "30-44", "45+"]),
        }
        detail_rows, gap_rows = [], []
        for attr, s in groups.items():
            rows = []
            for lbl, idx in s.groupby(s, observed=True).groups.items():
                yt, yp = y_te.loc[idx], y_pred.loc[idx]
                row = {"Attribute": attr, "Group": str(lbl), "Test N": len(idx), "Positive Count": int(yt.sum()), "Predicted Risky Share": round(float(yp.mean()), 4), "Recall": round(float(recall_score(yt, yp, zero_division=0)), 4), "Precision": round(float(precision_score(yt, yp, zero_division=0)), 4)}
                detail_rows.append(row); rows.append(row)
            gap_rows.append({"Attribute": attr, "Groups": len(rows), "Max Risky Share Gap": round(max(r["Predicted Risky Share"] for r in rows) - min(r["Predicted Risky Share"] for r in rows), 4), "Max Recall Gap": round(max(r["Recall"] for r in rows) - min(r["Recall"] for r in rows), 4), "Max Precision Gap": round(max(r["Precision"] for r in rows) - min(r["Precision"] for r in rows), 4)})
        if args.all_groups:
            print(f"Multi-group fairness audit (model_v2, RISK_THRESHOLD = {RISK_THRESHOLD})\n")
            print(pd.DataFrame(gap_rows).to_markdown(index=False) + "\n\n" + pd.DataFrame(detail_rows).to_markdown(index=False))
        if args.monitor:
            def _psi(exp_s, act_s, bins=10):
                exp, act = exp_s.dropna().to_numpy(), act_s.dropna().to_numpy()
                edges = np.unique(np.quantile(exp, np.linspace(0, 1, bins + 1)))
                if len(edges) < 2: return 0.0
                edges[0], edges[-1] = -np.inf, np.inf
                ep = np.clip(np.histogram(exp, bins=edges)[0] / len(exp), 1e-6, 1.0)
                ap = np.clip(np.histogram(act, bins=edges)[0] / len(act), 1e-6, 1.0)
                return float(np.sum((ap - ep) * np.log(ap / ep)))
            rate, psi_d, psi_r = float(y_te.mean()), _psi(x_tr["delay_min"], x_te["delay_min"]), _psi(x_tr["delay_ratio"], x_te["delay_ratio"])
            med_shift = abs(float(x_te["delay_min"].median()) - float(x_tr["delay_min"].median()))
            cg = gap_rows[0]
            checks = [
                {"signal": "actual_refund_rate", "value": round(rate, 4), "threshold": "0.1069 +/- 0.02", "status": "ALERT" if abs(rate - 0.1069) > 0.02 else "OK"},
                {"signal": "psi_delay_min", "value": round(psi_d, 4), "threshold": "< 0.20", "status": "ALERT" if psi_d >= 0.20 else "OK"},
                {"signal": "psi_delay_ratio", "value": round(psi_r, 4), "threshold": "< 0.20", "status": "ALERT" if psi_r >= 0.20 else "OK"},
                {"signal": "median_delay_min_shift", "value": round(med_shift, 4), "threshold": "< 5.0 min", "status": "ALERT" if med_shift >= 5.0 else "OK"},
                {"signal": "city_tier_precision_gap", "value": cg["Max Precision Gap"], "threshold": "<= 0.10", "status": "ALERT" if cg["Max Precision Gap"] > 0.10 else "OK"},
                {"signal": "city_tier_risky_share_gap", "value": cg["Max Risky Share Gap"], "threshold": "<= 0.05", "status": "ALERT" if cg["Max Risky Share Gap"] > 0.05 else "OK"},
            ]
            alerts = sum(c["status"] == "ALERT" for c in checks)
            print(f"Monitoring status: {'ALERT' if alerts else 'OK'} ({alerts} alert(s))")
            print(pd.DataFrame(checks).to_markdown(index=False))
            if args.fail_on_alert and alerts:
                sys.exit(1)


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
