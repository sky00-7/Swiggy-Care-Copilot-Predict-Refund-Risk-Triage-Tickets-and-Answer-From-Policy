import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rag import retrieve

SYSTEM_PROMPT_PATH = ROOT / "prompts" / "system_prompt.md"

# Chosen from evidence: all 12 in-scope queries score >= 0.2272 (Q04),
# while general out-of-scope queries tested score <= 0.1950.
MIN_SCORE = 0.22
REFUSAL_TEXT = "No policy found for this question."
INSUFFICIENT_MARKER = "INSUFFICIENT_CONTEXT"

_CONTEXT_BLOCK_RE = re.compile(
    r"(?:^|\n)Context:\s*\n(.*?)(?=\n(?:Goal|Constraint|Format|Example|History|Question):|\Z)",
    re.DOTALL,
)
_CHUNK_LINE_RE = re.compile(r"^\[?([A-Za-z0-9_-]+)\]?\s*[:\-]?\s*(.*)$")


def build_prompt(query: str, chunks, history=None) -> str:
    """Build one prompt string combining static system prompt, tagged Context, History, and Query."""
    static_prompt = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()
    if not chunks:
        context_body = INSUFFICIENT_MARKER
    else:
        lines = []
        for chunk in chunks:
            if isinstance(chunk, dict):
                raw_tag = str(
                    chunk.get("source")
                    or chunk.get("chunk_id")
                    or chunk.get("policy_id")
                    or chunk.get("tag")
                    or "MEMORY"
                ).strip("[] ")
                raw_lines = [part.strip() for part in str(chunk.get("text", "")).splitlines() if part.strip()]
                if len(raw_lines) >= 2 and re.match(r"^P\d+\s*-", raw_lines[0]):
                    text = f"{raw_lines[0]}: {' '.join(raw_lines[1:])}"
                else:
                    text = " ".join(raw_lines)
                lines.append(f"[{raw_tag}] {text}")
            else:
                text = " ".join(str(chunk).split())
                if text.startswith("["):
                    lines.append(text)
                else:
                    match = re.match(r"^(P\d+)\b", text)
                    tag = match.group(1) if match else "MEMORY"
                    lines.append(f"[{tag}] {text}")
        context_body = "\n".join(lines)

    context_section = f"Context:\n{context_body}"
    if "\nConstraint:" in static_prompt:
        before, after = static_prompt.split("\nConstraint:", 1)
        prompt = f"{before.rstrip()}\n\n{context_section}\n\nConstraint:{after}"
    else:
        prompt = f"{static_prompt}\n\n{context_section}"

    if history:
        if isinstance(history, str):
            hist_text = history.strip()
        else:
            hist_text = "\n".join(
                f"{m.get('role', 'user')}: {m.get('content', '')}" if isinstance(m, dict) else str(m)
                for m in history
            ).strip()
        if hist_text:
            prompt = f"{prompt}\n\nHistory:\n{hist_text}"

    return f"{prompt}\n\nQuestion: {query}"


def mock_llm(prompt: str) -> str:
    """Deterministically build an answer (<80 words) from the first Context chunk, or refuse."""
    match = _CONTEXT_BLOCK_RE.search(prompt)
    if not match:
        return REFUSAL_TEXT
    context_text = match.group(1).strip()
    if not context_text or context_text.startswith(INSUFFICIENT_MARKER):
        return REFUSAL_TEXT

    first_lines = [line.strip() for line in context_text.splitlines() if line.strip()]
    if not first_lines:
        return REFUSAL_TEXT

    line_match = _CHUNK_LINE_RE.match(first_lines[0])
    if not line_match:
        return REFUSAL_TEXT
    tag = line_match.group(1).upper() if line_match.group(1).lower() == "memory" else line_match.group(1)
    body = line_match.group(2).strip()

    # Include continuation lines of the first chunk if any precede the next tagged chunk
    for extra in first_lines[1:]:
        if extra.startswith("[") or re.match(r"^(P\d+|MEMORY)\b", extra):
            break
        body = f"{body} {extra}".strip()

    if not body:
        return REFUSAL_TEXT

    # Strip redundant leading "P05 - " prefix when the chunk text starts with its own ID
    body = re.sub(rf"^{re.escape(tag)}\s*-\s*", "", body).strip()

    words = body.split()
    if len(words) > 78:
        body = " ".join(words[:77]).rstrip(".,;:") + "..."
    return f"{body} [{tag}]"


def answer(query: str, k: int = 3) -> str:
    """Retrieve policy chunks, check MIN_SCORE sufficiency, build the prompt, and call mock_llm."""
    chunks = retrieve(query, k=k)
    sufficient = bool(chunks) and chunks[0]["score"] >= MIN_SCORE
    return mock_llm(build_prompt(query, chunks if sufficient else []))


if __name__ == "__main__":
    prompt_ok = build_prompt(
        "Amount debited from my UPI?",
        [{"chunk_id": "P05", "text": "P05 - Failed Payments\nReversed in 48 hours."}],
        history=[{"role": "user", "content": "Order failed"}],
    )
    for section in ("Goal:", "Context:", "Constraint:", "Format:", "Example:", "History:", "Question:"):
        assert section in prompt_ok

    assert mock_llm(prompt_ok).endswith("[P05]")
    assert len(mock_llm(prompt_ok).split()) < 80

    mem_prompt = build_prompt(
        "What did I order?",
        [{"source": "MEMORY", "text": "Customer ordered masala dosa and asked for a callback."}],
    )
    assert mock_llm(mem_prompt).endswith("[MEMORY]")

    empty_prompt = build_prompt("What is the capital of France?", [])
    assert mock_llm(empty_prompt) == REFUSAL_TEXT

    ans_in = answer("Amount debited from my UPI but the order did not go through")
    assert ans_in.endswith("[P05]") and len(ans_in.split()) < 80

    ans_out = answer("What is the capital of France?")
    assert ans_out == REFUSAL_TEXT

    print("In-scope sample:", ans_in)
    print("Out-of-scope sample:", ans_out)


# this code print MIN_SCORE evidence (in-scope vs out-of-scope top-1 scores) and sample answer() outputs
'''
in_scope = [
    "My food reached after an hour, do I get anything for the wait?",
    "How long until the money is back in my bank account after cancelling?",
    "They forgot to include my raita",
    "The biryani was stone cold and soggy when it arrived",
    "Amount debited from my UPI but the order did not go through",
    "Can I pay by cash for a 3000 rupee order?",
    "I changed my mind right after placing the order, any charge?",
    "Can I use two coupons together?",
    "I got a new SIM and need to update my registered number",
    "The app freezes whenever I open the cart",
    "Do Gold members pay delivery fee on small orders?",
    "Nobody solved my issue for three days, who do I talk to?",
]
out_of_scope = [
    "What is the capital of France?",
    "How do I bake a chocolate cake at home?",
    "Who won the cricket match yesterday?",
    "Do you sell laptops or mobile phones?",
    "What are your customer care executive salaries?",
    "What is your privacy policy on selling user data?",
]
for label, queries in [("In-scope", in_scope), ("Out-of-scope", out_of_scope)]:
    print(f"--- {label} ---")
    for q in queries:
        hit = retrieve(q, k=1)[0]
        print(f"{hit['score']:.4f} | {hit['chunk_id']} | {q} -> {answer(q)}")
'''

# this code print hallucination check table (12 in-scope + 3 out-of-scope queries, top-1 scores, MIN_SCORE, and pass counts)
'''
import pandas as pd

eval_queries = [
    ("Q01", "In-scope", "My food reached after an hour, do I get anything for the wait?", "P01"),
    ("Q02", "In-scope", "How long until the money is back in my bank account after cancelling?", "P02"),
    ("Q03", "In-scope", "They forgot to include my raita", "P03"),
    ("Q04", "In-scope", "The biryani was stone cold and soggy when it arrived", "P04"),
    ("Q05", "In-scope", "Amount debited from my UPI but the order did not go through", "P05"),
    ("Q06", "In-scope", "Can I pay by cash for a 3000 rupee order?", "P06"),
    ("Q07", "In-scope", "I changed my mind right after placing the order, any charge?", "P07"),
    ("Q08", "In-scope", "Can I use two coupons together?", "P08"),
    ("Q09", "In-scope", "I got a new SIM and need to update my registered number", "P09"),
    ("Q10", "In-scope", "The app freezes whenever I open the cart", "P10"),
    ("Q11", "In-scope", "Do Gold members pay delivery fee on small orders?", "P11"),
    ("Q12", "In-scope", "Nobody solved my issue for three days, who do I talk to?", "P12"),
    ("OOS1", "Out-of-scope", "What is the capital of Australia?", "Refusal"),
    ("OOS2", "Out-of-scope", "Recommend a good laptop under 60000 rupees", "Refusal"),
    ("OOS3", "Out-of-scope", "How do I invest in mutual funds?", "Refusal"),
]

rows = []
in_ok = 0
in_refused = 0
oos_ok = 0
for qid, qtype, q, expected in eval_queries:
    top1 = retrieve(q, k=1)[0]
    ans = answer(q)
    if qtype == "Out-of-scope":
        passed = ans == REFUSAL_TEXT
        oos_ok += int(passed)
        actual = "Refusal" if passed else ans.split()[-1].strip("[]")
    else:
        actual = "Refusal" if ans == REFUSAL_TEXT else ans.split()[-1].strip("[]")
        in_refused += int(ans == REFUSAL_TEXT)
        passed = actual == expected
        in_ok += int(passed)
    rows.append({
        "#": qid,
        "Type": qtype,
        "Question": q,
        "Top-1 Score": round(top1["score"], 4),
        "Expected": expected,
        "Returned": actual,
        "Pass": "Yes" if passed else "No",
    })

print(pd.DataFrame(rows).to_markdown(index=False))
print(f"\nMIN_SCORE: {MIN_SCORE}")
print(f"In-scope correct policy ID: {in_ok}/12")
print(f"In-scope wrongly refused: {in_refused}/12")
print(f"Out-of-scope correctly refused: {oos_ok}/3")
'''