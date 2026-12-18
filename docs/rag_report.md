# RAG Report

## Chunking

| Chunker                               | Method                                                                | Chunks |
|:--------------------------------------|:----------------------------------------------------------------------|-------:|
| Section chunker (`section_chunks`)    | One chunk per policy (`P01`–`P12`), keeping `policy_id` in each chunk |     12 |
| Fixed-size chunker (`fixed_chunks`)   | Fixed 200-char slices of `data/raw/policies.md` (`2,976` LF chars)    |     15 |

### Fixed-Size Chunks Cutting Words or Sentences

Chunk 1 (len=200): ' more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.\n\n## P02 - Refund Timelines\nApproved refunds go back to the original paym'
Chunk 2 (len=200): 'ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was pl'
Chunk 3 (len=200): 'aced.\n\n## P03 - Missing or Wrong Items\nA missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery'

- **Effect on meaning:** Chunk 1 starts mid-sentence without `P01`, mixes `P01` with `P02`, and splits `"payment"` (`"paym"`); Chunk 2 starts mid-word (`"ent"`), drops the `P02` header, and splits `"placed"` (`"pl"`); Chunk 3 starts mid-word (`"aced."`) and cuts off `P03` before `", whichever the customer prefers"`, breaking search tokens, policy attribution, and complete rules.

## Embeddings and Similarity

- **Largest absolute difference (`cosine_sim` vs. `sklearn.metrics.pairwise.cosine_similarity`, `66` pairs):** `8.336e-08` (`0.000000083362`, within `1e-6`).

## Retrieval Evaluation

### Hit@1 and Hit@3

| Method                     | hit@1          | hit@3          |
|:---------------------------|:---------------|:---------------|
| Semantic (Section)         | 10/12 (83.33%) | 11/12 (91.67%) |
| Semantic (Fixed-Size)      | 10/12 (83.33%) | 11/12 (91.67%) |
| Keyword Baseline (Section) | 6/12 (50.00%)  | 7/12 (58.33%)  |

### Top-1 Results per Question

| #   | Question                                                              | Correct   | Semantic (Section)   | Semantic (Fixed)   | Keyword (Section)   |
|:----|:----------------------------------------------------------------------|:----------|:---------------------|:-------------------|:--------------------|
| Q01 | My food reached after an hour, do I get anything for the wait?        | P01       | P04                  | C04 (P03, P04)     | P04                 |
| Q02 | How long until the money is back in my bank account after cancelling? | P02       | P02                  | C02 (P02)          | P02                 |
| Q03 | They forgot to include my raita                                       | P03       | P03                  | C03 (P02, P03)     | None (0)            |
| Q04 | The biryani was stone cold and soggy when it arrived                  | P04       | P04                  | C04 (P03, P04)     | P04                 |
| Q05 | Amount debited from my UPI but the order did not go through           | P05       | P05                  | C05 (P04, P05)     | P02                 |
| Q06 | Can I pay by cash for a 3000 rupee order?                             | P06       | P06                  | C07 (P06, P07)     | P01                 |
| Q07 | I changed my mind right after placing the order, any charge?          | P07       | P07                  | C08 (P07)          | P07                 |
| Q08 | Can I use two coupons together?                                       | P08       | P08                  | C09 (P07, P08)     | None (0)            |
| Q09 | I got a new SIM and need to update my registered number               | P09       | P09                  | C10 (P08, P09)     | P09                 |
| Q10 | The app freezes whenever I open the cart                              | P10       | P10                  | C12 (P10, P11)     | P10                 |
| Q11 | Do Gold members pay delivery fee on small orders?                     | P11       | P11                  | C07 (P06, P07)     | P11                 |
| Q12 | Nobody solved my issue for three days, who do I talk to?              | P12       | P03                  | C14 (P12)          | P02                 |

### Vocabulary Gaps (Keyword Fails, Semantic Succeeds)

- **Q01 (`P01`):** `"after an hour / wait"` vs. `"60 minutes after promised ETA"`
- **Q03 (`P03`):** `"forgot to include my raita"` vs. `"missing or incorrect item"`
- **Q05 (`P05`):** `"debited / did not go through"` vs. `"deducted / not confirmed"`
- **Q06 (`P06`):** `"pay / 3000 rupee / order"` vs. `"paid / 2000 INR / orders"`
- **Q08 (`P08`):** `"two coupons together"` vs. `"one promo code / not combinable"`
- **Q12 (`P12`, fixed semantic):** `"three days / talk to / issue"` vs. `"unresolved for 48 hours / senior care executive"`

### Semantic Retrieval Failures (Likely Reasons)

- **Q01 (`P01` — missed top-1 in both chunkers):** `"food reached after an hour"` omits `"late"`, `"ETA"`, and `"compensation"`, so `"food"` pulls `P04` (`Food Quality Complaints`) ahead of `P01`.
- **Q11 (`P11` — missed top-1 and top-3 in fixed-size chunks):** 200-char slicing splits `"delivery"` across `C12` (`"delive"`) and `C13` (`"ry"`) and mixes `P11` with `P10`/`P12`, so `C07` ranks higher.
- **Q12 (`P12` — missed top-1 and top-3 in section chunks):** Conversational wording (`"three days"`, `"who do I talk to"`) misses `"48 hours"` / `"escalated"` / `"senior care executive"`, while `P12`'s second sentence on `"high refund risk"` dilutes the full-section embedding.
