import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.llm import MIN_SCORE, build_prompt, mock_llm
from src.memory import Memory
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
    r"what(?:\s+is|'s)\s+my\s+city|where\s+am\s+i\s+from|"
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


def _format_memory_history(facts: dict, buffer_view: list[dict], recalled: list[dict]) -> str:
    """Format key facts, bounded buffer turns, and recalled turns for build_prompt history."""
    facts_line = (
        f"name={facts.get('name') or 'unknown'}, "
        f"city={facts.get('city') or 'unknown'}, "
        f"order_id={facts.get('order_id') or 'none'}"
    )
    buffer_lines = [f"{t['role']}: {t['text']}" for t in buffer_view] or ["(empty)"]
    recall_lines = [f"turn {r['turn']}: {r['text']}" for r in recalled] or ["(none)"]
    return (
        f"Key facts: {facts_line}\n"
        "Buffer view:\n" + "\n".join(buffer_lines) + "\n"
        "Recalled turns:\n" + "\n".join(recall_lines)
    )


def _format_memory_answer(facts: dict, recalled: list[dict], query: str) -> str:
    """Build [MEMORY] answer text from Memory facts or cosine-recalled turns."""
    q_words = {t for t in clean_text(query) if t not in STOP_WORDS}
    saved = {k: facts.get(k) for k in ("name", "city", "order_id") if facts.get(k) is not None}
    if saved and (q_words & {"name", "city", "order"}) and not (q_words & {"ask", "asked", "said", "turn", "earlier"}):
        return "Saved customer facts - " + ", ".join(f"{k}: {v}" for k, v in saved.items()) + "."
    if recalled:
        top = recalled[0]
        return f"In turn {top['turn']}, you asked: {top['text']}"
    if saved:
        return "Saved customer facts - " + ", ".join(f"{k}: {v}" for k, v in saved.items()) + "."
    return "No prior conversation details are available in memory."


def run_agent(message: str, session=None) -> dict:
    """Run Perceive, Reason, Act, and Observe in order and return {'answer': str, 'trace': list[dict]}."""
    # 1. Perceive
    raw_text = "" if message is None else str(message)
    match = _ORDER_TOKEN_RE.search(raw_text)
    triage_category, triage_confidence = classify_ticket(raw_text) if raw_text.strip() else (None, 0.0)
    perceived = {
        "raw_text": raw_text,
        "order_id": match.group(1) if match else None,
        # "category": classify_ticket(raw_text)[0] if raw_text.strip() else None,
        "category": triage_category,
        "category_confidence": triage_confidence,
    }
    order_id = perceived["order_id"]
    category = perceived["category"]

    # 2. Reason
    use_memory = isinstance(session, Memory)
    recalled: list[dict] = []
    if use_memory:
        recalled = session.recall(raw_text, k=2)
        buffer_view = session.history_for_prompt()
        session.add_turn("user", raw_text)
        facts = {
            "name": session.get_fact("name"),
            "city": session.get_fact("city"),
            "order_id": session.get_fact("order_id"),
        }
        prompt_history = _format_memory_history(facts, buffer_view, recalled)
    else:
        facts, history, _ = _session_data(session)
        prompt_history = history
    # this code extracted session facts and history directly from a dict/object before Memory class existed
    # facts, history, _ = _session_data(session)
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
        thought = f"Classified as '{category}' (conf={triage_confidence:.2f}) with no order lookup; search policy handbook."
        # this code passed only the raw query to search_policy before intent-gated hybrid retrieval
        # thought = f"Classified as '{category}' with no order lookup; search policy handbook."
        # actions = [("search_policy", {"query": raw_text.strip()})]
        actions = [(
            "search_policy",
            {
                "query": raw_text.strip(),
                "category": category,
                "category_confidence": triage_confidence,
            },
        )]

    # 3. Act
    trace, results = [], {}
    if refusal is not None:
        trace.append({"thought": thought, "action": "refuse", "action_input": {"message": raw_text}, "observation": {"error": refusal}})
    elif memory_query is not None:
        recalled_text = _format_memory_answer(facts, recalled, memory_query) if use_memory else _recall_memory(session, memory_query)
        # this code looked up memory using only keyword overlap before vector Memory recall existed
        # recalled = _recall_memory(session, memory_query)
        results["memory"] = recalled_text
        trace.append({"thought": thought, "action": "memory_lookup", "action_input": {"query": memory_query}, "observation": {"memory": recalled_text}})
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
        answer = mock_llm(build_prompt(raw_text, [{"source": "MEMORY", "text": results["memory"]}], history=prompt_history))
    elif "get_order_details" in results:
        d = results["get_order_details"]
        if "error" in d:
            err_text = f"Sorry, order {target_id} was not found in our records. Please double-check the order ID and try again."
            answer = mock_llm(build_prompt(raw_text, [{"source": "ORDER", "text": err_text}], history=prompt_history))
        else:
            c, r = results["check_delay_compensation"], results["predict_refund_risk"]
            summary = (
                f"Order {d['order_id']} ({d['city']}, {d['membership_level']}, {d['payment_mode']}, "
                f"INR {d['order_value_inr']}) took {d['actual_delivery_min']} minutes vs {d['promised_eta_min']} "
                f"promised (delay of {c['delay_min']} minutes); delay compensation is INR {c['compensation_inr']} "
                f"under {c['policy_id']} (refund risk {r['risk_probability']:.4f}, high risk: {r['above_threshold']})."
            )
            answer = mock_llm(build_prompt(raw_text, [{"source": c["policy_id"], "text": summary}], history=prompt_history))
    else:
        hits = results.get("search_policy", {}).get("results", [])
        chunks = hits if hits and hits[0]["score"] >= MIN_SCORE else []
        answer = mock_llm(build_prompt(raw_text, chunks, history=prompt_history))

    if use_memory:
        session.add_turn("AI", answer)

    return {"answer": answer, "trace": trace}


if __name__ == "__main__":
    scenarios = [
        (1, "ORD000266 was delivered so late, what do I get?", 104, 100, "P01"),
        (2, "Order ORD000047 arrived late", 58, 50, "P01"),
        (3, "ORD000009 reached after a long wait", 30, 50, "P01"),
        (4, "ORD000001 was a bit late", 29, 0, "P01"),
        (5, "ORD000002 was fine, just checking the status", 8, 0, "P01"),
        (6, "ORD999999 never reached me", None, None, "ORDER"),
        (7, "Where is ORD00026?", None, None, None),
        (8, "How long does a card refund take?", None, None, "P02"),
    ]
    for num, msg, exp_delay, exp_comp, exp_tag in scenarios:
        out = run_agent(msg, Memory())
        tools = [s["action"] for s in out["trace"] if s["action"] in _TOOLS]
        comp = next((s["observation"] for s in out["trace"] if s["action"] == "check_delay_compensation"), None)
        if exp_delay is not None:
            matched = comp is not None and comp["delay_min"] == exp_delay and comp["compensation_inr"] == exp_comp and out["answer"].endswith(f"[{exp_tag}]")
        elif num == 6:
            matched = tools == ["get_order_details"] and "not found" in out["answer"].lower()
        elif num == 7:
            matched = tools == [] and "malformed" in out["answer"].lower()
        else:
            matched = tools == ["search_policy"] and out["answer"].endswith("[P02]")
        assert matched, f"Scenario {num} failed: {out}"
        delay_str = f"{comp['delay_min']} min" if comp else "N/A"
        comp_str = f"INR {comp['compensation_inr']}" if comp else "N/A"
        print(f"S{num} | tools={tools} | delay={delay_str} | comp={comp_str} | match={matched}")


# this code print Task 5 12-turn scripted session transcript and assertions
'''
if __name__ == "__main__":
    scripted_turns = [
        "Hi, I am Aarav from Pune.",
        "My order ORD000266 was very late.",
        "Will I get any compensation for it?",
        "Also what is the refund timeline for UPI?",
        "Can I use two promo codes next time?",
        "How do I change my registered mobile number?",
        "Do Gold members get free delivery?",
        "The app freezes on the cart page.",
        "What is the cancellation fee after the restaurant accepts?",
        "Is Cash on Delivery allowed for a 2500 rupee order?",
        "Remind me which order I complained about and what is my name?",
        "What did I ask earlier about changing my number?"
    ]
    session = Memory()
    results_by_turn = {}
    for idx, msg in enumerate(scripted_turns, 1):
        recalled_before = session.recall(msg, k=2)
        out = run_agent(msg, session)
        kept = session.history_for_prompt()
        buf_tok = sum(len(t["text"].split()) for t in session.buffer)
        win_tok = sum(len(t["text"].split()) for t in kept)
        dropped = len(kept) < len(session.buffer)
        tools = [s["action"] for s in out["trace"] if s["action"] in _TOOLS]
        rec_str = ", ".join(f"T{r['turn']} ({r['score']:.4f})" for r in recalled_before) or "None"
        results_by_turn[idx] = (out["answer"], dropped, recalled_before)
        print(f"T{idx:02d} | tools={tools} | buffer={win_tok}/{buf_tok} tokens | dropped={dropped} | recalled={rec_str}")
        print(f"     user: {msg}")
        print(f"     ans : {out['answer']}")

    assert "ORD000266" in results_by_turn[3][0] and "INR 100" in results_by_turn[3][0]
    assert results_by_turn[11][1] is True and "Aarav" in results_by_turn[11][0] and "ORD000266" in results_by_turn[11][0]
    assert results_by_turn[12][2][0]["turn"] == 6 and "turn 6," in results_by_turn[12][0].lower()
'''


# this code print Memory integration smoke test (facts, vector recall, out-of-scope, buffer window)
'''
if __name__ == "__main__":
    mem = Memory()
    captured = {}
    _orig_build_prompt = build_prompt

    def _capture_prompt(*args, **kwargs):
        captured["prompt"] = _orig_build_prompt(*args, **kwargs)
        return captured["prompt"]

    build_prompt = _capture_prompt
    try:
        r1 = run_agent("Hi, I am Aarav from Bengaluru. Please check order ORD000266", mem)
        for i in range(1, 10):
            run_agent(f"Turn {i}: what is the general refund timeline policy for standard card orders?", mem)
        r_mem = run_agent("What is my name, city, and order ID?", mem)
        r_vec = run_agent("Do you remember my earlier message mentioning Aarav and Bengaluru?", mem)
        r_oos = run_agent("What is the weather in Nagpur?", mem)
    finally:
        build_prompt = _orig_build_prompt

    kept = mem.history_for_prompt()
    kept_words = sum(len(t["text"].split()) for t in kept)
    assert kept_words <= 150 and len(kept) < len(mem.buffer)
    assert "Key facts:" in captured["prompt"] and "Buffer view:" in captured["prompt"] and "Recalled turns:" in captured["prompt"]
    assert "Aarav" in r_mem["answer"] and "Bengaluru" in r_mem["answer"] and "ORD000266" in r_mem["answer"]
    assert "turn 1," in r_vec["answer"].lower() and "ORD000266" in r_vec["answer"]
    assert r_oos["answer"] == "No policy found for this question."
    print("Order turn:", r1["answer"])
    print("Facts recall:", r_mem["answer"])
    print("Vector recall:", r_vec["answer"])
    print("Out-of-scope:", r_oos["answer"])
    print(f"Buffer turns: {len(mem.buffer)} | Window turns: {len(kept)} ({kept_words}/150 words) | Vectors kept: {len(mem.vectors)}")
'''


# this code print previous task agent validation checks (empty, malformed ID, unknown ID, order, policy, and dict memory)
'''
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
'''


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
