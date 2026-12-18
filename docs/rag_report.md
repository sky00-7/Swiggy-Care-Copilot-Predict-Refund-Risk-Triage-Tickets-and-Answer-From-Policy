# RAG Report

## Chunking Comparison

| Chunker                               | Method                                                                | Chunks |
|:--------------------------------------|:----------------------------------------------------------------------|-------:|
| Section chunker (`section_chunks`)    | One chunk per policy (`P01`–`P12`), keeping `policy_id` in each chunk |     12 |
| Fixed-size chunker (`fixed_chunks`)   | Fixed 200-char slices of `data/raw/policies.md` (`2,976` LF chars)    |     15 |

- **Section chunks:** `12` (`P01` through `P12`).
- **Fixed-size chunks:** `15` (`14` chunks of `200` chars + `1` final chunk of `176` chars). Reading raw CRLF bytes instead of LF-normalized text gives `3,013` chars / `16` chunks.

## Fixed-Size Chunks Cutting Words or Sentences

--- Fixed-size chunk samples ---
Chunk 0 (len=200): '# Care Policy Handbook\n\n## P01 - Late Delivery Compensation\nWhen an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or'
Chunk 1 (len=200): ' more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.\n\n## P02 - Refund Timelines\nApproved refunds go back to the original paym'
Chunk 2 (len=200): 'ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was pl'

- **Effect on meaning:** Chunk 0 separates the 60-minute condition from its `100 INR` payout; Chunk 1 drops the `P01` header, mixes `P01` with `P02`, and splits `"payment"` (`"paym"`/`"ent"`); Chunk 2 drops the `P02` header and splits `"placed"` (`"pl"`/`"aced"`), hurting search, embeddings, and citations.

- **Choice for retrieval:** Use section chunking (`12` chunks, `P01`–`P12`) so each chunk stays complete, keeps real words intact, and carries its policy ID for citations.

## Embeddings and Similarity

| Embedding Matrix                       | Shape     | Columns Assertion |
|:---------------------------------------|:----------|------------------:|
| Section chunks (`section_embeddings`)  | (12, 384) |   `== 384` passed |
| Fixed-size chunks (`fixed_embeddings`) | (15, 384) |   `== 384` passed |

- **Model:** Reused `encode_texts()` from `src/text.py` (`all-MiniLM-L6-v2`, `EMBEDDING_DIM = 384`).
- **Custom similarity:** `cosine_sim(a, b)` in `src/rag.py` computes `np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))` in `float64` (returning `0.0` if either vector has zero norm).
- **Verification vs. `sklearn.metrics.pairwise.cosine_similarity`:** Tested all `66` unique pairs from the `12` section embeddings (`>= 20` required); assertion `< 1e-6` passed.
- **Largest absolute difference:** `8.336e-08` (`0.000000083362`).
