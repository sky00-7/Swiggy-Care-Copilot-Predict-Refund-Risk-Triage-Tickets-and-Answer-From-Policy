from datetime import date, datetime, timedelta, timezone
from typing import Annotated, Literal
from uuid import uuid4

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from src.agent import run_agent
from src.memory import Memory
from src.predict import RISK_THRESHOLD, SEGMENTS_PATH, predict_one
from src.text import classify_ticket

MODEL_VERSION = "v2"
NonBlankStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
KNOWN_CUSTOMERS = set(pd.read_csv(SEGMENTS_PATH)["customer_id"])

app = FastAPI(title="Swiggy Care Copilot API")
sessions: dict[str, Memory] = {}
reviews: dict[str, dict] = {}
tickets: dict[str, dict] = {}


class OrderInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_id: NonBlankStr
    order_date: date
    order_hour: int = Field(ge=0, le=23)
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: Literal[
        "Biryani", "Chinese", "Desserts", "Fast Food", "North Indian", "South Indian"
    ]
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["Card", "Cash on Delivery", "UPI", "Wallet"]
    weather: Literal["Clear", "Rain"]
    items_count: int = Field(ge=1)
    order_value_inr: float = Field(gt=0, allow_inf_nan=False)
    delivery_distance_km: float = Field(ge=0, allow_inf_nan=False)
    promised_eta_min: int = Field(ge=1)
    actual_delivery_min: int = Field(ge=0)
    restaurant_rating: float = Field(ge=0, le=5, allow_inf_nan=False)
    customer_age: float = Field(gt=0, allow_inf_nan=False)
    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: float = Field(gt=0, allow_inf_nan=False)
    is_high_value_order: bool


class TriageInput(BaseModel):
    ticket_text: NonBlankStr


class AskInput(BaseModel):
    message: NonBlankStr
    session_id: NonBlankStr


class ReviewDecisionInput(BaseModel):
    decision: Literal["approved", "rejected"]
    reviewer: NonBlankStr
    note: str = ""


class TicketTrackInput(BaseModel):
    ticket_id: NonBlankStr
    category: NonBlankStr
    resolved: bool = False


@app.get("/")
def root():
    # original endpoint list kept as comment:
    # return {
    #     "name": "Swiggy Care Copilot API",
    #     "docs": "/docs",
    #     "endpoints": ["/health", "/predict-risk", "/triage", "/ask"],
    # }
    return {
        "name": "Swiggy Care Copilot API",
        "docs": "/docs",
        "endpoints": [
            "/health", "/predict-risk", "/triage", "/ask",
            "/review-queue", "/review-queue/{review_id}/decision", "/tickets/track", "/escalations/check",
        ],
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.post("/predict-risk")
def predict_risk(order: OrderInput):
    if order.customer_id not in KNOWN_CUSTOMERS:
        raise HTTPException(status_code=400, detail=f"Unknown customer_id '{order.customer_id}'.")
    prob = predict_one(order.model_dump(mode="json"), version=MODEL_VERSION)
    above = bool(prob >= RISK_THRESHOLD)
    # original return without human-oversight queue kept as comment:
    # return {
    #     "risk_probability": round(prob, 4),
    #     "risk_threshold": RISK_THRESHOLD,
    #     "above_threshold": above,
    # }
    response = {
        "risk_probability": round(prob, 4),
        "risk_threshold": RISK_THRESHOLD,
        "above_threshold": above,
    }
    if above:
        review_id = f"REV-{uuid4().hex[:8].upper()}"
        reviews[review_id] = {
            "review_id": review_id, "customer_id": order.customer_id,
            "risk_probability": round(float(prob), 4), "risk_threshold": RISK_THRESHOLD,
            "status": "pending_review", "policy_id": "P12",
            "order_summary": {"city_tier": order.city_tier, "order_value_inr": order.order_value_inr, "delay_min": order.actual_delivery_min - order.promised_eta_min},
            "created_at": datetime.now(timezone.utc), "reviewed_by": None, "decision_note": None, "reviewed_at": None,
        }
        response["review_id"] = review_id
        response["review_status"] = "pending_review"
    return response


@app.get("/review-queue")
def get_review_queue(status: Literal["pending_review", "approved", "rejected"] | None = None):
    return {"items": [r for r in reviews.values() if status is None or r["status"] == status]}


@app.post("/review-queue/{review_id}/decision")
def decide_review(review_id: str, payload: ReviewDecisionInput):
    if review_id not in reviews:
        raise HTTPException(status_code=404, detail=f"Review item '{review_id}' not found.")
    reviews[review_id].update(status=payload.decision, reviewed_by=payload.reviewer, decision_note=payload.note.strip(), reviewed_at=datetime.now(timezone.utc))
    return reviews[review_id]


@app.post("/tickets/track")
def track_ticket(payload: TicketTrackInput):
    tickets[payload.ticket_id] = {
        "ticket_id": payload.ticket_id, "category": payload.category,
        "created_at": datetime.now(timezone.utc), "resolved": payload.resolved,
        "escalated": False, "escalated_at": None, "assigned_role": "care_executive",
        "response_sla_hours": None, "policy_id": "P12",
    }
    return tickets[payload.ticket_id]


@app.post("/escalations/check")
def check_escalations():
    now, escalated = datetime.now(timezone.utc), []
    for t in tickets.values():
        if not t["resolved"] and not t["escalated"] and now - t["created_at"] >= timedelta(hours=48):
            t.update(escalated=True, escalated_at=now, assigned_role="senior_care_executive", response_sla_hours=24)
            escalated.append(t)
    return {"escalated_count": len(escalated), "escalated": escalated}


@app.post("/triage")
def triage(payload: TriageInput):
    category, confidence = classify_ticket(payload.ticket_text)
    return {"category": category, "confidence": round(confidence, 4)}


@app.post("/ask")
def ask(payload: AskInput):
    session = sessions.setdefault(payload.session_id, Memory())
    return run_agent(payload.message, session)
