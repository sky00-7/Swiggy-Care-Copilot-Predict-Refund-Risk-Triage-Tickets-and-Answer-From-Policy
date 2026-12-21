# API Request Log

## Server Start Command

```powershell
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

## Summary

| Endpoint           | Case                          |   Status |   Latency (ms) |
|:-------------------|:------------------------------|---------:|---------------:|
| POST /predict-risk | Valid (row 0, high risk)      |      200 |         162.83 |
| POST /predict-risk | Valid (row 2, on-time)        |      200 |          18.6  |
| POST /predict-risk | Invalid (unknown customer_id) |      400 |           1.51 |
| POST /triage       | Valid (late delivery)         |      200 |          17.47 |
| POST /triage       | Valid (refund status)         |      200 |          11.38 |
| POST /triage       | Invalid (blank ticket_text)   |      422 |           1.46 |
| POST /ask          | Valid (order check + intro)   |      200 |          56.49 |
| POST /ask          | Valid (memory follow-up)      |      200 |          27.07 |
| POST /ask          | Invalid (blank message)       |      422 |           1.4  |

## POST /predict-risk

### 1. Valid (row 0, high risk) — HTTP 200 (162.83 ms)

Request:

```json
{
  "customer_id": "C0878",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766,
  "is_high_value_order": true
}
```

Response:

```json
{
  "risk_probability": 0.238,
  "risk_threshold": 0.2,
  "above_threshold": true
}
```

### 2. Valid (row 2, on-time) — HTTP 200 (18.6 ms)

Request:

```json
{
  "customer_id": "C0361",
  "order_date": "2026-02-27",
  "order_hour": 23,
  "city_tier": "Metro",
  "cuisine_category": "Fast Food",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 3,
  "order_value_inr": 241,
  "delivery_distance_km": 3.4,
  "promised_eta_min": 25,
  "actual_delivery_min": 25,
  "restaurant_rating": 4.1,
  "customer_age": 35.0,
  "customer_tenure_days": 555,
  "orders_last_90d": 15,
  "avg_order_value_inr": 290,
  "is_high_value_order": false
}
```

Response:

```json
{
  "risk_probability": 0.0353,
  "risk_threshold": 0.2,
  "above_threshold": false
}
```

### 3. Invalid (unknown customer_id) — HTTP 400 (1.51 ms)

Request:

```json
{
  "customer_id": "C999999",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766,
  "is_high_value_order": true
}
```

Response:

```json
{
  "detail": "Unknown customer_id 'C999999'."
}
```

## POST /triage

### 1. Valid (late delivery) — HTTP 200 (17.47 ms)

Request:

```json
{
  "ticket_text": "My order arrived 50 minutes late and the food is cold."
}
```

Response:

```json
{
  "category": "late_delivery",
  "confidence": 0.5754
}
```

### 2. Valid (refund status) — HTTP 200 (11.38 ms)

Request:

```json
{
  "ticket_text": "I cancelled yesterday, when will my refund hit my card?"
}
```

Response:

```json
{
  "category": "refund_status",
  "confidence": 0.9682
}
```

### 3. Invalid (blank ticket_text) — HTTP 422 (1.46 ms)

Request:

```json
{
  "ticket_text": "   "
}
```

Response:

```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "ticket_text"
      ],
      "msg": "String should have at least 1 character",
      "input": "   ",
      "ctx": {
        "min_length": 1
      }
    }
  ]
}
```

## POST /ask

### 1. Valid (order check + intro) — HTTP 200 (56.49 ms)

Request:

```json
{
  "session_id": "demo-1",
  "message": "Hi, I am Aarav. Check ORD000266."
}
```

Response:

```json
{
  "answer": "Order ORD000266 (Bengaluru, Gold, UPI, INR 406) took 134 minutes vs 30 promised (delay of 104 minutes); delay compensation is INR 100 under P01 (refund risk 0.7854, high risk: True). [P01]",
  "trace": [
    {
      "thought": "Order ID ORD000266 available; run get_order_details, check_delay_compensation, and predict_refund_risk.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value_inr": 406,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "Order ID ORD000266 available; run get_order_details, check_delay_compensation, and predict_refund_risk.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Order ID ORD000266 available; run get_order_details, check_delay_compensation, and predict_refund_risk.",
      "action": "predict_refund_risk",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "risk_probability": 0.7854,
        "risk_threshold": 0.2,
        "above_threshold": true
      }
    }
  ]
}
```

### 2. Valid (memory follow-up) — HTTP 200 (27.07 ms)

Request:

```json
{
  "session_id": "demo-1",
  "message": "What is my name and order ID?"
}
```

Response:

```json
{
  "answer": "Saved customer facts - name: Aarav, order_id: ORD000266. [MEMORY]",
  "trace": [
    {
      "thought": "Memory question (no order ID) -> recall facts or past turn as [MEMORY] without calling tools.",
      "action": "memory_lookup",
      "action_input": {
        "query": "What is my name and order ID?"
      },
      "observation": {
        "memory": "Saved customer facts - name: Aarav, order_id: ORD000266."
      }
    }
  ]
}
```

### 3. Invalid (blank message) — HTTP 422 (1.4 ms)

Request:

```json
{
  "session_id": "demo-1",
  "message": "   "
}
```

Response:

```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "message"
      ],
      "msg": "String should have at least 1 character",
      "input": "   ",
      "ctx": {
        "min_length": 1
      }
    }
  ]
}
```

## Batch vs Real-Time (`src/predict.py`)

Measured with `src/predict.py` (champion `model_v2.pkl`, `RISK_THRESHOLD = 0.2`) on `data/processed/orders_clean.csv` (4,000 orders):

| Mode                      |   Orders Scored |   Total Time (ms) |   Per-Order Time (ms) |
|:--------------------------|----------------:|------------------:|----------------------:|
| Real-time (`predict_one`) |             100 |           1853.91 |               18.54   |
| Batch (`predict_batch`)   |            4000 |             80.25 |                0.0201 |

- **Use batch (`predict_batch`)** for offline jobs like a nightly list of orders to check proactively, weekly risk summaries, or fairness/monitoring audits across `city_tier`. It loads the model and segment lookup once and scores all 4,000 orders in `80.25 ms` (`0.0201 ms` per order).
- **Use real-time (`predict_one`)** for interactive requests like a live chat message in `/ask` or a single order scored by `/predict-risk`. It returns one order's probability immediately (`18.54 ms` average per call) without building or writing a CSV file.
- **Why the gap is so large (~924× per order):** `predict_one` reloads `model_v2.pkl` and `customer_segments.csv` on every call and builds features for one row, while `predict_batch` pays that setup cost once and vectorizes over all 4,000 rows.
- **Takeaway:** `18.54 ms` is already fast enough for a single user waiting in chat, while `predict_batch` is the right choice whenever hundreds or thousands of orders need scoring together.
