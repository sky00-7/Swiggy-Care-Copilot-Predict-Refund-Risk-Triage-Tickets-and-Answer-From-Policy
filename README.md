# Swiggy Care Copilot

## Overview

Local Python prototype for refund-risk prediction, ticket triage, and policy-grounded support answers served via FastAPI. Runs offline on CPU using synthetic data and a plain-Python `mock_llm` (no paid APIs or cloud hosting).

## Setup

```powershell
python -m pip install -r requirements.txt
```

- `all-MiniLM-L6-v2` downloads once from Hugging Face without a key, then runs from local cache.
- NLTK corpora (`stopwords`, plus `wordnet` and `averaged_perceptron_tagger_eng` when `preprocess()` runs) auto-download on first run if missing (no key needed).
- On macOS, run `brew install libomp` before XGBoost. On Intel Macs, PyTorch `2.2.2` needs `numpy<2`, `transformers<5`, and `sentence-transformers<6`.
- Tested on **Python 3.14.7**; see [requirements.txt](requirements.txt) for exact package pins.

## How to reproduce

Run from the repository root, in order:

```powershell
python -m pip install -r requirements.txt
python src/generate_data.py
# python src/data.py      # write block commented out; produces orders_clean.csv
python src/features.py
python src/segments.py
python src/train.py
# python src/text.py      # train blocks commented out; produces ticket_tfidf_v1.pkl, ticket_mlp_v1.pt
python src/rag.py
```

Extra print, write, and training blocks across `src/` (including `src/data.py` for `orders_clean.csv` and `src/text.py` for `ticket_tfidf_v1.pkl` / `ticket_mlp_v1.pt`) are commented out so the files run smoothly and cleanly without extra output or accidentally overwriting committed artifacts; uncomment them only if regenerating from scratch. `src/rag.py` rebuilds `data/processed/policy_store.jsonl` when run directly (`__main__`).

## Run the API

```powershell
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Interactive docs: `http://127.0.0.1:8000/docs` (click an endpoint row → **Try it out** → edit the JSON input → **Execute** → inspect the status code and JSON response).

| Endpoint             | Purpose                                                                                            |
|:---------------------|:---------------------------------------------------------------------------------------------------|
| `GET /`              | API name, docs link, and endpoint list                                                             |
| `GET /health`        | Status and active model version (`v2`)                                                             |
| `POST /predict-risk` | Validates 19 order fields (`extra="forbid"`), rejects unknown `customer_id` (`400`), returns score, and queues high-risk orders (`above_threshold: true`) as `pending_review` |
| `POST /triage`       | Classifies `ticket_text` via `classify_ticket`, returns `category` and `confidence`                |
| `POST /ask`          | Runs `run_agent(message, session)` with per-`session_id` `Memory`, returns `answer` and `trace`    |
| `GET /review-queue`  | Lists high-risk orders queued for human review (optional `status` filter)                          |
| `POST /review-queue/{review_id}/decision` | Records a human `approved`/`rejected` decision with reviewer and note (`P12`) |
| `POST /tickets/track` | Registers a support ticket for 48-hour SLA escalation tracking (`P12`)                            |
| `POST /escalations/check` | Escalates unresolved tickets older than 48 hours to `senior_care_executive` (`24h` SLA)       |

Logs and the batch vs real-time benchmark (`predict_one`: `18.54 ms`/order across 100 calls vs `predict_batch`: `80.25 ms` total, `0.0201 ms`/order across 4,000 orders) are in [docs/api_log.md](docs/api_log.md).

## Results summary

| Component                                                  | Precision   | Recall   | F1 / Macro-F1   | ROC AUC / CV           | hit@1          | hit@3          |
|:-----------------------------------------------------------|:------------|:---------|:----------------|:-----------------------|:---------------|:---------------|
| Part B — Champion (`model_v2.pkl`, Tuned XGBoost, thr=0.5) | 0.9474      | 0.2118   | 0.3462          | 0.7955 (CV 0.7740)     | -              | -              |
| Part B — Champion (`model_v2.pkl`, Tuned XGBoost, thr=0.2) | 0.3838      | 0.4471   | 0.4130          | 0.7955 (Cost INR 6555) | -              | -              |
| Part C — Classifier 1 (`ticket_tfidf_v1.pkl`, TF-IDF + LR) | -           | -        | 0.9388          | -                      | -              | -              |
| Part C — Classifier 2 (`ticket_mlp_v1.pt`, MiniLM + MLP)   | -           | -        | 0.9612          | -                      | -              | -              |
| Part D — Semantic Retrieval (Section chunks)               | -           | -        | -               | -                      | 10/12 (83.33%) | 11/12 (91.67%) |
| Part D — Semantic Retrieval (Fixed-size chunks)            | -           | -        | -               | -                      | 10/12 (83.33%) | 11/12 (91.67%) |
| Part D — Keyword Baseline (Section chunks)                 | -           | -        | -               | -                      | 6/12 (50.00%)  | 7/12 (58.33%)  |

Source reports: [modelling_report.md](docs/modelling_report.md), [text_report.md](docs/text_report.md), and [rag_report.md](docs/rag_report.md).

## Model card

- **Intended use:** Local decision-support prototype for refund risk, ticket routing (6 classes), and policy Q&A via `mock_llm`. Not for unreviewed automated rejections or live production use.
- **Data:** **Synthetic data** from `src/generate_data.py` (`4,080` raw / `4,000` clean orders, `900` balanced tickets, `12` policies). No real customer data or PII.
- **Metrics:** See [Results summary](#results-summary). Part D's `MIN_SCORE = 0.22` refused `3/3` out-of-scope and `0/12` in-scope questions (`10/12` exact policy IDs).
- **Human-oversight rule:** Per `P12` ([policies.md](data/raw/policies.md)), **every order flagged high refund risk (`above_threshold: true`, probability `>= 0.2`) must be reviewed by a human before any automatic rejection**, and **unresolved tickets older than 48 hours must escalate to a senior care executive** (24-hour response). Low-confidence triage predictions should also go to manual review.

### Fairness findings (Part B, `city_tier` at `RISK_THRESHOLD = 0.2`)

| city_tier   |   Test N |   Positive Count |   Predicted Risky Share |   Recall |   Precision |
|:------------|---------:|-----------------:|------------------------:|---------:|------------:|
| Metro       |      634 |               67 |                  0.1088 |   0.4328 |      0.4203 |
| Tier-2      |      166 |               18 |                  0.1807 |   0.5    |      0.3    |

- **Predicted risky share gap (`0.0719`):** Borderline (`Tier-2` flagged ~1.66× as often despite similar base rates).
- **Recall gap (`0.0672`):** Acceptable (~1 order out of `18`).
- **Precision gap (`0.1203`):** Too wide if sustained (`70%` false alarms in `Tier-2` vs `58%` in `Metro`). Indicative only (`18` `Tier-2` positives); mitigate with group-specific threshold calibration on validation/CV probabilities.

### Known limitations

- Synthetic data only; real-world accuracy, drift, and fairness will differ.
- `RISK_THRESHOLD = 0.2` (Part B) and choosing Classifier 2 (Part C) used test-set outcomes, which may slightly overstate out-of-sample scores.
- Part A cleaning stats and Part B K-Means segmentation were computed across all rows.
- Classifier 2 missed `7/180` test tickets when a secondary `"also ..."` complaint pulled the embedding.
- Section retrieval missed top-1 on `Q01` (`P04` vs `P01`) and `Q12` (`P03` vs `P12`).
- `app.py` keeps `sessions`, `reviews`, and `tickets` in memory (single worker, lost on restart), uses `mock_llm`, and reloads `model_v2.pkl` and `customer_segments.csv` per `/predict-risk` call.

## Monitoring and retraining

| Signal                                                   | Baseline                                         | Retraining Trigger                                                                                   |
|:---------------------------------------------------------|:-------------------------------------------------|:-----------------------------------------------------------------------------------------------------|
| Actual refund rate (weekly rolling)                      | 10.69% (train set)                               | Shifts by more than +/-2 percentage points for 2 straight weeks, or cost at threshold 0.2 rises >15% |
| Delivery delay distribution (`delay_min`, `delay_ratio`) | Part A orders distribution                       | PSI >= 0.2 or median `delay_min` shifts by >= 5 min over a 14-day window                             |
| Ticket category mix & triage confidence (`POST /triage`) | 16.67% per class (balanced)                      | Any class share shifts >= 5 pp, or 7-day mean confidence < 0.75 (>15% below 0.60)                    |
| Fairness gap across `city_tier`                          | Precision gap `0.1203`; risky-share gap `0.0719` | Monthly batch audit shows precision gap > 0.10 or risky-share gap > 0.05                             |

Run `python src/predict.py --all-groups` for the multi-group fairness audit and `python src/predict.py --monitor` (add `--fail-on-alert` for automated exit codes) for drift and fairness monitoring checks.

## Versioning

- **Git:** `app.py`, `src/*.py`, `requirements.txt`, `prompts/system_prompt.md`, `docs/*.md`, `models/model_registry.md`, `README.md`, and `data/raw/policies.md`.
- **DVC (data/model storage):** `data/raw/orders.csv`, `data/raw/tickets.csv`, `data/processed/*.csv`, `data/processed/policy_store.jsonl`, and `models/*.pkl`, `models/*.pt`.
- **Why code alone cannot reproduce a model:** Weights depend on the exact training rows, labels, feature distributions, class balance, and library versions. Changing the data changes the fitted model, metrics, and threshold even with identical code and seeds—so data and model snapshots must be versioned alongside code.

## Responsible AI checklist

| Item                                    | Status  | Evidence / Reason                                                                                                                                                                                                                                                                      |
|:----------------------------------------|:--------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Data representativeness                 | not met | Synthetic data (`src/generate_data.py`); not tested on real-world data.                                                                                                                                                                                                                |
| Missing data and outliers handled       | met     | Mean/median imputation, 80 duplicates removed, IQR outliers flagged via `is_high_value_order` (`docs/data_audit.md`, Data Cleaning Decisions; `src/data.py`).                                                                                                                          |
| Bias evaluated on all groups            | met     | Audited all 6 attributes (`city_tier`, `membership_level`, `payment_mode`, `cuisine_category`, `weather`, `age_band`) via `python src/predict.py --all-groups`; results and small-sample gaps reported in `docs/modelling_report.md`.                                                    |
| Stability under cross-validation        | met     | 5-fold stratified CV ROC AUC reported (`docs/modelling_report.md`, Model Comparison & Hyperparameter Tuning; champion CV `0.7740`).                                                                                                                                                    |
| Explainability                          | met     | L1/L2 sparsity and RF impurity/permutation importances (`docs/modelling_report.md`), `[P01]`-`[P12]` citations (`docs/rag_report.md`), agent trace (`src/agent.py`).                                                                                                                  |
| Privacy                                 | met     | Synthetic IDs only, no real PII, local `mock_llm` and `localhost` API (`src/generate_data.py`, `src/llm.py`, `app.py`).                                                                                                                                                                |
| Human oversight for high-risk decisions | met     | Implemented directly in `app.py` (`/review-queue`, `/review-queue/{review_id}/decision`, `/tickets/track`, `/escalations/check`): flags high-risk orders as `pending_review` and escalates unresolved tickets `>= 48h` (`P12`). In-memory prototype (resets on restart).                 |
| Continuous monitoring                   | met     | Implemented via `python src/predict.py --monitor` (`--fail-on-alert`) checking refund-rate delta, `delay_min`/`delay_ratio` PSI, median delay shift, and `city_tier` fairness gaps; currently flags the 2 `city_tier` fairness alerts on the test split. Local CLI job (not cloud cron). |

## Repository layout

| Part   | Code                                                      | Key Outputs / Docs                                                                                                                     |
|:-------|:----------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------|
| A      | `src/generate_data.py`, `src/data.py`, `src/features.py`  | `data/raw/*`, `orders_clean.csv`, `orders_features.csv`, `docs/data_audit.md`, `docs/eda_findings.md`                                  |
| B      | `src/segments.py`, `src/train.py`, `src/predict.py`       | `customer_segments.csv`, `orders_model.csv`, `models/segmenter.pkl`, `model_v1.pkl`, `model_v2.pkl`, `model_registry.md`, `docs/modelling_report.md` |
| C      | `src/text.py`                                             | `models/ticket_tfidf_v1.pkl`, `ticket_mlp_v1.pt`, `docs/text_report.md`                                                                |
| D      | `src/rag.py`, `src/llm.py`                                | `data/processed/policy_store.jsonl`, `prompts/system_prompt.md`, `docs/rag_report.md`                                                  |
| E      | `src/tools.py`, `src/memory.py`, `src/agent.py`           | `docs/agent_report.md`                                                                                                                 |
| F      | `app.py`                                                  | `docs/api_log.md`                                                                                                                      |

## Versions used

- `Python==3.14.7`
- `fastapi==0.168.4`
- `joblib==1.6.0`
- `nltk==3.10.4`
- `numpy==2.5.1`
- `pandas==3.1.2`
- `pydantic==2.14.4`
- `scikit-learn==1.10.0`
- `sentence-transformers==6.3.0`
- `tabulate==0.10.0`
- `torch==2.15.0`
- `uvicorn==0.58.0`
- `xgboost==3.4.1`
