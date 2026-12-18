import re
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.text import EMBEDDING_DIM, encode_texts

POLICIES_PATH = ROOT / "data" / "raw" / "policies.md"
SECTION_RE = re.compile(
    r"^## (P\d+)\s*-\s*(.+?)\n(.*?)(?=^## P\d+\s*-|\Z)",
    re.MULTILINE | re.DOTALL,
)
CHUNK_SIZE = 200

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


def cosine_sim(a, b) -> float:
    """Compute cosine similarity from the dot product and vector magnitudes."""
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    if denom == 0.0:
        return 0.0
    return float(np.dot(va, vb) / denom)


if __name__ == "__main__":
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


# this code print section and fixed-size chunk counts and fixed-size chunks 0, 1, and 2
'''
print(f"Section chunks: {len(section_chunks)}")
print(f"Fixed-size chunks (200 chars): {len(fixed_chunks)}")
for idx in (0, 1, 2):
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
