import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.llm import MIN_SCORE, build_prompt, mock_llm
from src.text import STOP_WORDS, classify_ticket, clean_text
from src.tools import (
    ORDER_ID_RE,
    check_delay_compensation,
    get_order_details,
    predict_refund_risk,
    search_policy,
)

_ORDER_TOKEN_RE = re.compile(r"\b(ord[-_]?[A-Za-z0-9]*\d[A-Za-z0-9]*)\b", re.IGNORECASE)
_LATENESS_RE = re.compile(r"\b(late|delay|delayed|compensation|compensate|credit|eta|overdue)\b", re.IGNORECASE)
_MEMORY_RE = re.compile(
    r"\b(what\s+did\s+i\s+(?:ask|say|tell|mention)|which\s+turn|earlier\s+(?:question|turn|message)|"
    r"recall(?:ed)?|do\s+you\s+remember|remember\s+my|what(?:\s+is|'s)\s+my\s+name|who\s+am\s+i|"
    r"what\s+(?:is|was)\s+my\s+order(?:\s+id)?)\b",
    re.IGNORECASE,
)

_TOOLS = {
    "get_order_details": get_order_details,
    "check_delay_compensation": check_delay_compensation,
    "predict_refund_risk": predict_refund_risk,
    "search_policy": search_policy,
}

RULE_TABLE = {
    "R1": "Empty message -> refuse politely without calling tools.",
    "R2": "Malformed order ID (fails ORD + 6 digits) -> refuse politely without calling tools.",
    "R3": "Memory question (no order ID) -> recall facts or past turn as [MEMORY] without calling tools.",
    "R4": "Valid order ID (any class), or remembered order ID for lateness/compensation -> get_order_details, then check_delay_compensation + predict_refund_risk if found.",
    "R5": "Policy or general care question (uses class label path) -> search_policy + MIN_SCORE gate.",
}


def _session_data(session) -> tuple[dict, list, list]:
    """Extract (facts, history, turns) from a dict or session object."""
    if session is None:
        return {}, [], []
    get = session.get if isinstance(session, dict) else lambda k, d=None: getattr(session, k, d)
    facts = get("facts") or {}
    history = get("history") or get("buffer") or []
    return dict(facts), list(history), list(get("turns") or history)


def _recall_memory(session, query: str) -> str:
    """Return the best matching past turn or saved facts string for [MEMORY]."""
    facts, _, turns = _session_data(session)
    q_words = {t for t in clean_text(query) if t not in STOP_WORDS}
    if facts and (q_words & {"name", "order"}) and not (q_words & {"ask", "asked", "said", "turn", "earlier"}):
        return "Saved customer facts - " + ", ".join(f"{k}: {v}" for k, v in facts.items() if v is not None) + "."
    best = max(
        (
            (
                len(q_words & {t for t in clean_text(x.get("user", str(x)) if isinstance(x, dict) else str(x)) if t not in STOP_WORDS}),
                x.get("turn", i) if isinstance(x, dict) else i,
                x.get("user", str(x)) if isinstance(x, dict) else str(x),
            )
            for i, x in enumerate(turns, 1)
        ),
        default=(0, 0, ""),
        key=lambda item: item[0],
    )
    if best[0] > 0:
        return f"In turn {best[1]}, you asked: {best[2]}"
    if facts:
        return "Saved customer facts - " + ", ".join(f"{k}: {v}" for k, v in facts.items() if v is not None) + "."
    return "No prior conversation details are available in memory."


def run_agent(message: str, session=None) -> dict:
    """Run Perceive, Reason, Act, and Observe in order and return {'answer': str, 'trace': list[dict]}."""
    # 1. Perceive
    raw_text = "" if message is None else str(message)
    match = _ORDER_TOKEN_RE.search(raw_text)
    perceived = {
        "raw_text": raw_text,
        "order_id": match.group(1) if match else None,
        "category": classify_ticket(raw_text)[0] if raw_text.strip() else None,
    }
    order_id = perceived["order_id"]
    category = perceived["category"]

    # 2. Reason
    facts, history, _ = _session_data(session)
    remembered_id = facts.get("order_id") if ORDER_ID_RE.fullmatch(str(facts.get("order_id", ""))) else None
    refusal, memory_query, target_id, actions = None, None, None, []

    if not raw_text.strip():
        thought = RULE_TABLE["R1"]
        refusal = "Please enter a non-empty message with your order ID or question so I can help."
    elif order_id is not None and not ORDER_ID_RE.fullmatch(order_id):
        thought = f"Order ID '{order_id}' is malformed (must be ORD + 6 digits); refuse without calling tools."
        refusal = (
            f"Order ID '{order_id}' is malformed. Please provide an order ID starting with 'ORD' "
            "followed by exactly 6 digits (for example, ORD000266)."
        )
    elif order_id is None and _MEMORY_RE.search(raw_text):
        thought, memory_query = RULE_TABLE["R3"], raw_text
    elif order_id is not None or (remembered_id and (_LATENESS_RE.search(raw_text) or category == "late_delivery")):
        target_id = order_id or remembered_id
        thought = f"Order ID {target_id} available; run get_order_details, check_delay_compensation, and predict_refund_risk."
        actions = [
            ("get_order_details", {"order_id": target_id}),
            ("check_delay_compensation", {"order_id": target_id}),
            ("predict_refund_risk", {"order_id": target_id}),
        ]
    else:
        thought = f"Classified as '{category}' with no order lookup; search policy handbook."
        actions = [("search_policy", {"query": raw_text.strip()})]

    # 3. Act
    trace, results = [], {}
    if refusal is not None:
        trace.append({"thought": thought, "action": "refuse", "action_input": {"message": raw_text}, "observation": {"error": refusal}})
    elif memory_query is not None:
        recalled = _recall_memory(session, memory_query)
        results["memory"] = recalled
        trace.append({"thought": thought, "action": "memory_lookup", "action_input": {"query": memory_query}, "observation": {"memory": recalled}})
    else:
        for name, kwargs in actions:
            obs = _TOOLS[name](**kwargs)
            results[name] = obs
            trace.append({"thought": thought, "action": name, "action_input": kwargs, "observation": obs})
            if name == "get_order_details" and "error" in obs:
                break

    # 4. Observe
    if refusal is not None:
        answer = refusal
    elif "memory" in results:
        answer = mock_llm(build_prompt(raw_text, [{"source": "MEMORY", "text": results["memory"]}], history=history))
    elif "get_order_details" in results:
        d = results["get_order_details"]
        if "error" in d:
            err_text = f"Sorry, order {target_id} was not found in our records. Please double-check the order ID and try again."
            answer = mock_llm(build_prompt(raw_text, [{"source": "ORDER", "text": err_text}], history=history))
        else:
            c, r = results["check_delay_compensation"], results["predict_refund_risk"]
            summary = (
                f"Order {d['order_id']} ({d['city']}, {d['membership_level']}, {d['payment_mode']}, "
                f"INR {d['order_value_inr']}) took {d['actual_delivery_min']} minutes vs {d['promised_eta_min']} "
                f"promised (delay of {c['delay_min']} minutes); delay compensation is INR {c['compensation_inr']} "
                f"under {c['policy_id']} (refund risk {r['risk_probability']:.4f}, high risk: {r['above_threshold']})."
            )
            answer = mock_llm(build_prompt(raw_text, [{"source": c["policy_id"], "text": summary}], history=history))
    else:
        hits = results.get("search_policy", {}).get("results", [])
        chunks = hits if hits and hits[0]["score"] >= MIN_SCORE else []
        answer = mock_llm(build_prompt(raw_text, chunks, history=history))

    return {"answer": answer, "trace": trace}


if __name__ == "__main__":
    assert [s["action"] for s in run_agent("   ")["trace"]] == ["refuse"]
    assert [s["action"] for s in run_agent("Check order ORD00026")["trace"]] == ["refuse"]
    r_miss = run_agent("Check order ORD999999")
    assert [s["action"] for s in r_miss["trace"]] == ["get_order_details"]
    assert r_miss["trace"][0]["observation"] == {"error": "Order 'ORD999999' not found."}
    assert "ORD999999" in r_miss["answer"]

    r266 = run_agent("Check order ORD000266")
    assert all(set(s) == {"thought", "action", "action_input", "observation"} for s in r266["trace"])
    assert [s["action"] for s in r266["trace"]] == ["get_order_details", "check_delay_compensation", "predict_refund_risk"]
    assert "104 minutes" in r266["answer"] and "INR 100" in r266["answer"]
    assert "30 minutes" in run_agent("My order ORD003639 was late")["answer"] and "INR 50" in run_agent("My order ORD003639 was late")["answer"]
    assert "29 minutes" in run_agent("My order ORD000001 was late")["answer"] and "INR 0" in run_agent("My order ORD000001 was late")["answer"]
    r_pol = run_agent("How long until the money is back in my bank account after cancelling?")
    assert r_pol["answer"].endswith("[P02]")
    assert run_agent("What is the weather in Nagpur?")["answer"] == "No policy found for this question."

    demo = {"facts": {"name": "Aarav", "order_id": "ORD000266"}, "turns": [{"turn": 6, "user": "I got a new SIM and need to update my registered mobile number"}]}
    r_mem = run_agent("What is my name and order ID?", demo)
    assert "Aarav" in r_mem["answer"]
    assert "turn 6" in run_agent("What did I ask earlier about my registered mobile number?", demo)["answer"].lower()
    assert "104 minutes" in run_agent("Am I eligible for delay compensation on my order?", demo)["answer"]
    print("Validation: empty/ORD00026 -> 0 tools; ORD999999 ->", [s["action"] for s in r_miss["trace"]], "|", r_miss["answer"])
    print("Order sample:", r266["answer"], "| trace:", [s["action"] for s in r266["trace"]])
    print("Policy sample:", r_pol["answer"], "| trace:", [s["action"] for s in r_pol["trace"]])
    print("Memory sample:", r_mem["answer"], "| trace:", [s["action"] for s in r_mem["trace"]])


# this code print the Rule Table (Reason Stage) for docs/agent_report.md
'''
import pandas as pd

rule_rows = [
    {"Rule": "R1", "Condition": "Empty or whitespace message", "Tools / Action": "None (`refuse`)", "Observe Output": "Polite prompt for message"},
    {"Rule": "R2", "Condition": "Malformed order ID (not `ORD` + 6 digits)", "Tools / Action": "None (`refuse`)", "Observe Output": "Polite `ORD` + 6 digits format help"},
    {"Rule": "R3", "Condition": "Memory question (no order ID)", "Tools / Action": "None (`memory_lookup`)", "Observe Output": "`[MEMORY]` first -> `mock_llm`"},
    {"Rule": "R4", "Condition": "Valid order ID (any class), or remembered ID for delay/credit", "Tools / Action": "`get_order_details`, `check_delay_compensation`, `predict_refund_risk`", "Observe Output": "Stop if missing; else `P01` summary -> `mock_llm`"},
    {"Rule": "R5", "Condition": "Policy / general care question (class path)", "Tools / Action": "`search_policy`", "Observe Output": "Top-3 if `>= 0.22` else `[]` -> `mock_llm`"},
]
print(pd.DataFrame(rule_rows).to_markdown(index=False))
'''

# this code print the Validation Behaviour table for docs/agent_report.md
'''
import pandas as pd

cases = [
    ("Empty / whitespace message", "   "),
    ("Malformed order ID", "Check order ORD00026"),
    ("Unknown well-formed order ID", "Check order ORD999999"),
]
val_rows = []
for case, msg in cases:
    out = run_agent(msg)
    tools = [f"`{s['action']}`" for s in out["trace"] if s["action"] in _TOOLS]
    val_rows.append({"Case": case, "Input": repr(msg), "Tool Calls": ", ".join(tools) or "None (0)", "Answer": out["answer"]})
print(pd.DataFrame(val_rows).to_markdown(index=False))
'''
