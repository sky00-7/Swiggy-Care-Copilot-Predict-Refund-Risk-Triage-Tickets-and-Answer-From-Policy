import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rag import cosine_sim
from src.text import encode_texts
from src.tools import ORDER_ID_RE

MAX_CONTEXT_TOKENS = 150

_MY_NAME_RE = re.compile(r"\b(?i:my\s+name\s+is)\s+([A-Za-z]+)\b")
_IAM_NAME_RE = re.compile(r"\b(?i:i\s+am)\s+([A-Z][a-z]+)\b")
_CITY_RE = re.compile(r"\b(?i:from)\s+([A-Z][a-z]+)\b")
_ORDER_ID_MATCH_RE = re.compile(rf"\b({ORDER_ID_RE.pattern})\b")


class Memory:
    """Stores full conversation buffer, key facts, and embedded user turns."""

    def __init__(self):
        self.buffer: list[dict] = []
        self.facts: dict = {}
        self.vectors: list[dict] = []
        self._turn_count: int = 0

    def _update_facts(self, text: str) -> None:
        """Update name, city, and last mentioned valid order ID from a user turn."""
        name_match = _MY_NAME_RE.search(text) or _IAM_NAME_RE.search(text)
        if name_match:
            self.facts["name"] = name_match.group(1)
        city_match = _CITY_RE.search(text)
        if city_match:
            self.facts["city"] = city_match.group(1)
        order_match = _ORDER_ID_MATCH_RE.search(text)
        if order_match:
            self.facts["order_id"] = order_match.group(1)

    def get_fact(self, key: str, default=None):
        """Safely read a saved fact using dict.get() with a default."""
        return self.facts.get(key, default)

    def add_turn(self, role: str, text: str) -> None:
        """Append a turn to the buffer; for user turns also update facts and vector memory."""
        role_norm = {"user": "user", "ai": "AI"}.get(str(role).strip().lower())
        if role_norm is None:
            raise ValueError(f"Unsupported role '{role}'. Expected 'user' or 'AI'.")
        text_str = "" if text is None else str(text)
        self.buffer.append({"role": role_norm, "text": text_str})
        if role_norm == "user":
            self._turn_count += 1
            self._update_facts(text_str)
            if text_str.strip():
                self.vectors.append({
                    "turn": self._turn_count,
                    "text": text_str,
                    "vector": encode_texts(text_str)[0],
                })

    def recall(self, query: str, k: int = 2) -> list[dict]:
        """Return the k most similar past user turns by cosine similarity."""
        if k <= 0 or not self.vectors or not str(query).strip():
            return []
        query_vec = encode_texts(str(query))[0]
        scored = [
            {"turn": item["turn"], "text": item["text"], "score": cosine_sim(query_vec, item["vector"])}
            for item in self.vectors
        ]
        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:k]

    def history_for_prompt(self, max_tokens: int = MAX_CONTEXT_TOKENS) -> list[dict]:
        """Return the most recent buffer turns fitting within max_tokens whitespace words."""
        if max_tokens <= 0:
            return []
        selected: list[dict] = []
        total_words = 0
        for turn in reversed(self.buffer):
            words = len(turn["text"].split())
            if total_words + words > max_tokens:
                break
            selected.append(turn)
            total_words += words
        selected.reverse()
        return selected


if __name__ == "__main__":
    mem = Memory()
    assert mem.get_fact("name", "unknown") == "unknown"
    assert mem.get_fact("city", "unknown") == "unknown"
    assert mem.get_fact("order_id", "none") == "none"

    mem.add_turn("user", "Hi, I am Aarav from Bengaluru. My order ORD000266 is late.")
    mem.add_turn("AI", "Checking order ORD000266 for you.")
    for i in range(1, 10):
        mem.add_turn("user", f"Follow up message {i} asking about general delivery guidelines and standard service timings across the city today.")
        mem.add_turn("AI", f"Reply {i}: standard policy applies for delivery guidelines and service timings across the city today.")

    kept = mem.history_for_prompt()
    kept_words = sum(len(t["text"].split()) for t in kept)
    assert kept_words <= MAX_CONTEXT_TOKENS
    assert len(kept) < len(mem.buffer)
    assert mem.get_fact("name") == "Aarav"
    assert mem.get_fact("city") == "Bengaluru"
    assert mem.get_fact("order_id") == "ORD000266"

    recalled = mem.recall("delay on order ORD000266", k=2)
    assert len(recalled) == 2 and recalled[0]["turn"] == 1
    print(f"Facts: name={mem.get_fact('name')}, city={mem.get_fact('city')}, order_id={mem.get_fact('order_id')}")
    print(f"Buffer turns: {len(mem.buffer)} | Prompt window turns: {len(kept)} ({kept_words}/{MAX_CONTEXT_TOKENS} words)")
    print(f"Top recalled turn: turn {recalled[0]['turn']} (score={recalled[0]['score']:.4f}) -> {recalled[0]['text']}")
