import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.text import EMBEDDING_DIM, STOP_WORDS, clean_text, encode_texts

POLICIES_PATH = ROOT / "data" / "raw" / "policies.md"
STORE_PATH = ROOT / "data" / "processed" / "policy_store.jsonl"
SECTION_RE = re.compile(
    r"^## (P\d+)\s*-\s*(.+?)\n(.*?)(?=^## P\d+\s*-|\Z)",
    re.MULTILINE | re.DOTALL,
)
CHUNK_SIZE = 200


def cosine_sim(a, b) -> float:
    """Compute cosine similarity from the dot product and vector magnitudes."""
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    if denom == 0.0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def _load_store(store=None) -> list[dict]:
    """Load store entries from STORE_PATH, a JSONL path, or an in-memory list."""
    if store is None or isinstance(store, (str, Path)):
        path = STORE_PATH if store is None else Path(store)
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return store


def retrieve(query: str, k: int = 3, store=None) -> list[dict]:
    """Embed query, score every chunk by cosine similarity, and return top k matches."""
    if k <= 0:
        return []
    entries = _load_store(store)
    query_vec = encode_texts(query)[0]
    scored = [
        {
            "chunk_id": entry["chunk_id"],
            "text": entry["text"],
            "score": cosine_sim(query_vec, entry["vector"]),
        }
        for entry in entries
    ]
    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:k]


def keyword_retrieve(query: str, k: int = 3, store=None) -> list[dict]:
    """Score chunks by shared non-stopword query terms and return top k positive matches."""
    if k <= 0:
        return []
    entries = _load_store(store)
    q_words = {tok for tok in clean_text(query) if tok not in STOP_WORDS}
    scored = []
    for entry in entries:
        c_words = {tok for tok in clean_text(entry["text"]) if tok not in STOP_WORDS}
        overlap = len(q_words & c_words)
        if overlap > 0:
            scored.append({"chunk_id": entry["chunk_id"], "text": entry["text"], "score": overlap})
    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:k]


CATEGORY_POLICY_MAP = {
    "late_delivery": ("P01",),
    "refund_status": ("P02",),
    "wrong_or_missing_item": ("P03",),
    "food_quality": ("P04",),
    "payment_failure": ("P05", "P06", "P07", "P08", "P11"),
    "app_or_account": ("P09", "P10"),
}


def hybrid_retrieve(
    query: str,
    k: int = 3,
    store=None,
    kw_weight: float = 0.12,
    category: str | None = None,
    category_confidence: float = 0.0,
    intent_boost: float = 0.15,
    min_confidence: float = 0.70,
    min_score: float = 0.22,
) -> list[dict]:
    """Combine semantic similarity, normalized keyword overlap, and confidence-gated intent boost.

    Preserves raw semantic scores whenever the top semantic hit is below `min_score`
    so out-of-scope queries continue to be refused by the existing MIN_SCORE gate.
    """
    if k <= 0:
        return []
    entries = _load_store(store)
    query_vec = encode_texts(query)[0]
    q_words = {tok for tok in clean_text(query) if tok not in STOP_WORDS}

    raw_scored = [
        (entry, cosine_sim(query_vec, entry["vector"]))
        for entry in entries
    ]
    max_sem = max((sem for _, sem in raw_scored), default=0.0)
    if max_sem < min_score:
        out = [
            {
                "chunk_id": entry["chunk_id"],
                "text": entry["text"],
                "score": sem,
                "semantic_score": sem,
                "keyword_overlap": 0.0,
                "intent_boost": 0.0,
            }
            for entry, sem in raw_scored
        ]
        out.sort(key=lambda item: item["score"], reverse=True)
        return out[:k]

    candidates = (
        CATEGORY_POLICY_MAP.get(category, ())
        if category and category_confidence >= min_confidence
        else ()
    )
    scored = []
    for entry, sem in raw_scored:
        c_words = {tok for tok in clean_text(entry["text"]) if tok not in STOP_WORDS}
        kw_overlap = (len(q_words & c_words) / len(q_words)) if q_words else 0.0
        ib = intent_boost if entry["chunk_id"] in candidates else 0.0
        scored.append({
            "chunk_id": entry["chunk_id"],
            "text": entry["text"],
            "score": sem + kw_weight * kw_overlap + ib,
            "semantic_score": sem,
            "keyword_overlap": kw_overlap,
            "intent_boost": ib,
        })
    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:k]


if __name__ == "__main__":
    handbook_text = POLICIES_PATH.read_text(encoding="utf-8")

    # (a) Section chunker: one chunk per policy section (P01 to P12), keeping policy_id
    section_chunks = [
        {
            "policy_id": m.group(1),
            "title": m.group(2).strip(),
            "text": f"{m.group(1)} - {m.group(2).strip()}\n{m.group(3).strip()}",
        }
        for m in SECTION_RE.finditer(handbook_text)
    ]

    # (b) Fixed-size chunker: 200-character slices of the full handbook text
    fixed_chunks = [
        handbook_text[i : i + CHUNK_SIZE]
        for i in range(0, len(handbook_text), CHUNK_SIZE)
    ]

    # Embed both sets of chunks with all-MiniLM-L6-v2 (reusing Part C's encode_texts)
    section_embeddings = encode_texts([c["text"] for c in section_chunks])
    fixed_embeddings = encode_texts(fixed_chunks)
    assert section_embeddings.shape == (len(section_chunks), EMBEDDING_DIM)
    assert fixed_embeddings.shape == (len(fixed_chunks), EMBEDDING_DIM)

    # Persist section-chunk store (chunk ID, original text, vector) to data/processed/
    policy_store = [
        {
            "chunk_id": chunk["policy_id"],
            "text": chunk["text"],
            "vector": vec.tolist(),
        }
        for chunk, vec in zip(section_chunks, section_embeddings)
    ]
    STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STORE_PATH.write_text(
        "\n".join(json.dumps(entry) for entry in policy_store) + "\n",
        encoding="utf-8",
    )

    assert [c["policy_id"] for c in section_chunks] == [f"P{i:02d}" for i in range(1, 13)]
    assert all(c["policy_id"] in c["text"] for c in section_chunks)
    assert "".join(fixed_chunks) == handbook_text
    assert all(len(c) == CHUNK_SIZE for c in fixed_chunks[:-1])
    assert 0 < len(fixed_chunks[-1]) <= CHUNK_SIZE

    pairs = [
        (section_embeddings[i], section_embeddings[j])
        for i in range(len(section_embeddings))
        for j in range(i + 1, len(section_embeddings))
    ]
    assert len(pairs) >= 20
    diffs = [
        abs(cosine_sim(a, b) - float(cosine_similarity([a], [b])[0, 0]))
        for a, b in pairs
    ]
    max_diff = max(diffs)
    assert max_diff < 1e-6, f"Max diff {max_diff} exceeds 1e-6"
    print(f"Verified pairs: {len(pairs)} | max abs diff vs sklearn: {max_diff:.3e} ({max_diff:.12f})")

    loaded_store = [json.loads(line) for line in STORE_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(loaded_store) == 12
    assert all(
        set(item) == {"chunk_id", "text", "vector"} and len(item["vector"]) == EMBEDDING_DIM
        for item in loaded_store
    )
    hits = retrieve("my order is 60 minutes late", k=3)
    assert len(hits) == 3
    assert [h["score"] for h in hits] == sorted([h["score"] for h in hits], reverse=True)
    assert "P01" in [h["chunk_id"] for h in hits]
    assert keyword_retrieve("Can I use two coupons together?") == []
    assert keyword_retrieve("Do Gold members pay delivery fee on small orders?")[0]["chunk_id"] == "P11"
    print(f"Store entries: {len(loaded_store)} | top hit: {hits[0]['chunk_id']} ({hits[0]['score']:.4f})")


# this code print section and fixed-size chunk counts and fixed-size chunks 1, 2, and 3
'''
print(f"Section chunks: {len(section_chunks)}")
print(f"Fixed-size chunks (200 chars): {len(fixed_chunks)}")
for idx in (1, 2, 3):
    print(f"Chunk {idx} (len={len(fixed_chunks[idx])}): {fixed_chunks[idx]!r}")
'''

# this code print embedding matrix shapes and cosine_sim vs sklearn max absolute difference
'''
pairs = [
    (section_embeddings[i], section_embeddings[j])
    for i in range(len(section_embeddings))
    for j in range(i + 1, len(section_embeddings))
]
diffs = [
    abs(cosine_sim(a, b) - float(cosine_similarity([a], [b])[0, 0]))
    for a, b in pairs
]
max_diff = max(diffs)
print(f"Section chunks: {len(section_chunks)} | embeddings shape: {section_embeddings.shape}")
print(f"Fixed-size chunks (200 chars): {len(fixed_chunks)} | embeddings shape: {fixed_embeddings.shape}")
print(f"Verified pairs: {len(pairs)} | max abs diff vs sklearn: {max_diff:.3e} ({max_diff:.12f})")
'''

# this code print top-k retrieved chunks for a sample query
'''
for hit in retrieve("my order is 60 minutes late", k=3):
    print(f"{hit['chunk_id']} ({hit['score']:.4f}): {hit['text']}")
'''

# this code print retrieval evaluation tables (hit@1, hit@3, and top-1 per question) for section semantic, fixed semantic, and keyword baseline
'''
import pandas as pd

eval_questions = [
    ("Q01", "My food reached after an hour, do I get anything for the wait?", "P01"),
    ("Q02", "How long until the money is back in my bank account after cancelling?", "P02"),
    ("Q03", "They forgot to include my raita", "P03"),
    ("Q04", "The biryani was stone cold and soggy when it arrived", "P04"),
    ("Q05", "Amount debited from my UPI but the order did not go through", "P05"),
    ("Q06", "Can I pay by cash for a 3000 rupee order?", "P06"),
    ("Q07", "I changed my mind right after placing the order, any charge?", "P07"),
    ("Q08", "Can I use two coupons together?", "P08"),
    ("Q09", "I got a new SIM and need to update my registered number", "P09"),
    ("Q10", "The app freezes whenever I open the cart", "P10"),
    ("Q11", "Do Gold members pay delivery fee on small orders?", "P11"),
    ("Q12", "Nobody solved my issue for three days, who do I talk to?", "P12"),
]

sec_spans = [
    (m.group(1), m.start(), m.start() + len(m.group(0).rstrip()))
    for m in SECTION_RE.finditer(handbook_text)
]
fixed_store = []
fixed_overlaps = {}
for idx, (chunk, vec) in enumerate(zip(fixed_chunks, fixed_embeddings)):
    cid = f"C{idx:02d}"
    c_start, c_end = idx * CHUNK_SIZE, idx * CHUNK_SIZE + len(chunk)
    fixed_overlaps[cid] = [pid for pid, s, e in sec_spans if max(c_start, s) < min(c_end, e)]
    fixed_store.append({"chunk_id": cid, "text": chunk, "vector": vec.tolist()})

summary = {
    "Semantic (Section)": [0, 0],
    "Semantic (Fixed-Size)": [0, 0],
    "Keyword Baseline (Section)": [0, 0],
}
rows = []
for qid, question, gold in eval_questions:
    sec_hits = retrieve(question, k=3)
    fix_hits = retrieve(question, k=3, store=fixed_store)
    kw_hits = keyword_retrieve(question, k=3)

    sec_ids = [h["chunk_id"] for h in sec_hits]
    fix_ids = [h["chunk_id"] for h in fix_hits]
    kw_ids = [h["chunk_id"] for h in kw_hits]

    summary["Semantic (Section)"][0] += int(sec_ids[0] == gold)
    summary["Semantic (Section)"][1] += int(gold in sec_ids)
    summary["Semantic (Fixed-Size)"][0] += int(gold in fixed_overlaps[fix_ids[0]])
    summary["Semantic (Fixed-Size)"][1] += int(any(gold in fixed_overlaps[cid] for cid in fix_ids))
    summary["Keyword Baseline (Section)"][0] += int(bool(kw_ids) and kw_ids[0] == gold)
    summary["Keyword Baseline (Section)"][1] += int(gold in kw_ids)

    fix_top1 = f"{fix_ids[0]} ({', '.join(fixed_overlaps[fix_ids[0]])})"
    kw_top1 = kw_ids[0] if kw_ids else "None (0)"
    rows.append({
        "#": qid,
        "Question": question,
        "Correct": gold,
        "Semantic (Section)": sec_ids[0],
        "Semantic (Fixed)": fix_top1,
        "Keyword (Section)": kw_top1,
    })

summary_rows = [
    {
        "Method": name,
        "hit@1": f"{h1}/12 ({h1 / 12 * 100:.2f}%)",
        "hit@3": f"{h3}/12 ({h3 / 12 * 100:.2f}%)",
    }
    for name, (h1, h3) in summary.items()
]
print(pd.DataFrame(summary_rows).to_markdown(index=False))
print()
print(pd.DataFrame(rows).to_markdown(index=False))
'''
