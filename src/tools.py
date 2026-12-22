import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.predict import RISK_THRESHOLD, predict_one
from src.rag import hybrid_retrieve, retrieve

ORDERS_PATH = ROOT / "data" / "processed" / "orders_clean.csv"
ORDER_ID_RE = re.compile(r"ORD[0-9]{6}")


def _get_row(order_id: str) -> dict:
    """Validate order_id and return the raw order row dict or an error dict."""
    if not isinstance(order_id, str) or not ORDER_ID_RE.fullmatch(order_id):
        return {"error": f"Malformed order_id '{order_id}'. Expected 'ORD' followed by 6 digits."}
    df = pd.read_csv(ORDERS_PATH)
    match = df[df["order_id"] == order_id]
    return {"error": f"Order '{order_id}' not found."} if match.empty else match.iloc[0].to_dict()


def get_order_details(order_id: str) -> dict:
    """Look up an order in orders_clean.csv and return delivery, billing, and delay details."""
    row = _get_row(order_id)
    if "error" in row:
        return row
    return {
        "order_id": str(row["order_id"]),
        "city": str(row["city"]),
        "payment_mode": str(row["payment_mode"]),
        "promised_eta_min": int(row["promised_eta_min"]),
        "actual_delivery_min": int(row["actual_delivery_min"]),
        "delay_min": int(row["actual_delivery_min"] - row["promised_eta_min"]),
        "order_value_inr": int(row["order_value_inr"]),
        "membership_level": str(row["membership_level"]),
    }


def check_delay_compensation(order_id: str) -> dict:
    """Apply policy P01 late-delivery credit rules and return delay, INR amount, and policy ID."""
    details = get_order_details(order_id)
    if "error" in details:
        return details
    delay = details["delay_min"]
    amount = 100 if delay >= 60 else (50 if delay >= 30 else 0)
    return {"order_id": details["order_id"], "delay_min": delay, "compensation_inr": amount, "policy_id": "P01"}


def predict_refund_risk(order_id: str) -> dict:
    """Build Part A features for an order, score with model_v2.pkl, and compare to RISK_THRESHOLD."""
    row = _get_row(order_id)
    if "error" in row:
        return row
    prob = predict_one(row, version="v2")
    return {
        "order_id": str(row["order_id"]),
        "risk_probability": round(prob, 4),
        "risk_threshold": RISK_THRESHOLD,
        "above_threshold": bool(prob >= RISK_THRESHOLD),
    }


def search_policy(query: str, category: str | None = None, category_confidence: float = 0.0) -> dict:
    """Retrieve the top-3 matching policy sections using hybrid semantic, keyword, and intent-gated scoring."""
    if not isinstance(query, str) or not query.strip():
        return {"error": "Query must be a non-empty string."}
    # this code used pure semantic retrieval before hybrid_retrieve was added
    # return {"query": query.strip(), "results": retrieve(query.strip(), k=3)}
    return {
        "query": query.strip(),
        "results": hybrid_retrieve(
            query.strip(),
            k=3,
            category=category,
            category_confidence=category_confidence,
        ),
    }


if __name__ == "__main__":
    for bad in ("ORD123", "ord000266", "123456", "ORD999999", "", None):
        assert "error" in get_order_details(bad)
        assert "error" in check_delay_compensation(bad)
        assert "error" in predict_refund_risk(bad)

    d266 = get_order_details("ORD000266")
    c266 = check_delay_compensation("ORD000266")
    r266 = predict_refund_risk("ORD000266")
    p_res = search_policy("How long does a refund take?")
    assert d266["delay_min"] == 104
    assert c266 == {"order_id": "ORD000266", "delay_min": 104, "compensation_inr": 100, "policy_id": "P01"}
    assert check_delay_compensation("ORD003639")["compensation_inr"] == 50   # delay == 30
    assert check_delay_compensation("ORD000001")["compensation_inr"] == 0    # delay == 29
    assert r266["above_threshold"] is True
    assert p_res["results"][0]["chunk_id"] == "P02"
    assert "error" in search_policy("   ")
    print("get_order_details:", d266)
    print("check_delay_compensation:", c266)
    print("predict_refund_risk:", r266)
    print("search_policy top-1:", p_res["results"][0]["chunk_id"], round(p_res["results"][0]["score"], 4))


# this code print boundary-delay (29, 30, 104) and invalid/missing order_id outputs
'''
for oid in ("ORD000001", "ORD003639", "ORD000266", "ORD123", "ORD999999"):
    print(oid, "->", check_delay_compensation(oid))
'''
