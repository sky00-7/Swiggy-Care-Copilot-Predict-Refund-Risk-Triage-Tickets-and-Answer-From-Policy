from datetime import date
from typing import Annotated, Literal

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


@app.get("/")
def root():
    return {
        "name": "Swiggy Care Copilot API",
        "docs": "/docs",
        "endpoints": ["/health", "/predict-risk", "/triage", "/ask"],
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.post("/predict-risk")
def predict_risk(order: OrderInput):
    if order.customer_id not in KNOWN_CUSTOMERS:
        raise HTTPException(status_code=400, detail=f"Unknown customer_id '{order.customer_id}'.")
    prob = predict_one(order.model_dump(mode="json"), version=MODEL_VERSION)
    return {
        "risk_probability": round(prob, 4),
        "risk_threshold": RISK_THRESHOLD,
        "above_threshold": bool(prob >= RISK_THRESHOLD),
    }


@app.post("/triage")
def triage(payload: TriageInput):
    category, confidence = classify_ticket(payload.ticket_text)
    return {"category": category, "confidence": round(confidence, 4)}


@app.post("/ask")
def ask(payload: AskInput):
    session = sessions.setdefault(payload.session_id, Memory())
    return run_agent(payload.message, session)
