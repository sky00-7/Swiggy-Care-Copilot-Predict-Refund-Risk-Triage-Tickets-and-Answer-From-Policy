import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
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

if __name__ == "__main__":
    assert [c["policy_id"] for c in section_chunks] == [f"P{i:02d}" for i in range(1, 13)]
    assert all(c["policy_id"] in c["text"] for c in section_chunks)
    assert "".join(fixed_chunks) == handbook_text
    assert all(len(c) == CHUNK_SIZE for c in fixed_chunks[:-1])
    assert 0 < len(fixed_chunks[-1]) <= CHUNK_SIZE

    print(f"Section chunks: {len(section_chunks)}")
    print(f"Fixed-size chunks (200 chars): {len(fixed_chunks)}")
    for idx in (0, 1, 2):
        print(f"Chunk {idx} (len={len(fixed_chunks[idx])}): {fixed_chunks[idx]!r}")
