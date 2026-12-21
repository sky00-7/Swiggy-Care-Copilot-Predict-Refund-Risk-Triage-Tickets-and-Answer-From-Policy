# Swiggy Care Copilot

Local Python project for predicting refund risk, classifying customer-care tickets, answering questions from approved policy content, and serving everything through a FastAPI app. It runs fully offline on CPU using a deterministic synthetic dataset and a plain-Python `mock_llm` (no paid APIs or cloud deployment).

# Setup

From the repository root, create and activate a virtual environment if desired, then install the pinned dependencies:

```powershell
python -m pip install -r requirements.txt
```

Notes:
- `all-MiniLM-L6-v2` downloads once from Hugging Face without a key, then runs locally from cache.
- On macOS, run `brew install libomp` before using XGBoost. On Intel Macs, PyTorch `2.2.2` is the latest build and needs `numpy<2`, `transformers<5`, and `sentence-transformers<6`.
- `tabulate` is included because pandas uses it to generate aligned Markdown tables in the reports.

# How to reproduce

Run these commands from the repository root, in order:

```powershell
python -m pip install -r requirements.txt
python src/generate_data.py
python src/features.py
python src/segments.py
python src/train.py
```

These commands recreate the raw data (`data/raw/orders.csv`, `data/raw/tickets.csv`, `data/raw/policies.md`), derived feature/segment tables (`orders_features.csv`, `customer_segments.csv`, `orders_model.csv`), and refund-risk models (`models/model_v1.pkl`, `models/model_v2.pkl`, `models/segmenter.pkl`). `src/data.py` (`orders_clean.csv`) and `src/text.py` (`ticket_tfidf_v1.pkl`, `ticket_mlp_v1.pt`) have their write/train blocks commented out, so those committed outputs are ready to use as-is. `src/rag.py` builds and writes `data/processed/policy_store.jsonl` when run or imported.

# Running the API

Start the FastAPI server on `localhost` from the repository root:

```powershell
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Endpoints (interactive docs at `http://127.0.0.1:8000/docs`):
- `GET /health` — returns server status and active model version (`v2`).
- `POST /predict-risk` — validates the 19 cleaned-order fields (`extra="forbid"`), rejects unknown `customer_id` with HTTP `400`, and returns `risk_probability`, `risk_threshold` (`0.2`), and `above_threshold`.
- `POST /triage` — classifies `ticket_text` via `classify_ticket` (`all-MiniLM-L6-v2` + PyTorch MLP) and returns `category` and `confidence`.
- `POST /ask` — runs `run_agent(message, session)` with one in-memory `Memory` per `session_id` and returns `answer` and `trace`.

See [docs/api_log.md](docs/api_log.md) for real request/response JSON logs, latency measurements, and the batch vs real-time benchmark (`predict_one`: `18.54 ms`/order across 100 calls vs `predict_batch`: `80.25 ms` total, `0.0201 ms`/order across 4,000 orders).

# What each part covers

- **Part A (Data & Features):** Cleaning (`src/data.py`), feature engineering (`src/features.py`), and customer segmentation (`src/segments.py`) — documented in `docs/data_audit.md` and `docs/eda_findings.md`.
- **Part B (Refund Risk Model):** Training and tuning (`src/train.py`), real-time and batch scoring (`src/predict.py`), saved artifacts (`models/model_v1.pkl`, `models/model_v2.pkl`, `models/model_registry.md`) — documented in `docs/modelling_report.md`.
- **Part C (Ticket Classifier):** Preprocessing, TF-IDF + Logistic Regression (`models/ticket_tfidf_v1.pkl`), and `all-MiniLM-L6-v2` + PyTorch MLP (`models/ticket_mlp_v1.pt`) in `src/text.py` — documented in `docs/text_report.md`.
- **Part D (RAG & Mock LLM):** Policy chunking/retrieval (`src/rag.py`) and grounded `mock_llm` (`src/llm.py`, `prompts/system_prompt.md`) — documented in `docs/rag_report.md`.
- **Part E (Care Agent):** Tools (`src/tools.py`), session memory (`src/memory.py`), and ReAct-style loop (`src/agent.py`) — documented in `docs/agent_report.md`.
- **Part F (Serving):** FastAPI app (`app.py`), request log and batch vs real-time benchmark (`docs/api_log.md`).

# Repository layout

- `app.py` — FastAPI server serving `/health`, `/predict-risk`, `/triage`, and `/ask`
- `requirements.txt` — pinned free, open-source dependencies
- `data/raw/` — generated source data (`orders.csv`, `tickets.csv`, `policies.md`), kept untouched
- `data/processed/` — derived datasets (`orders_clean.csv`, `orders_features.csv`, `customer_segments.csv`, `orders_model.csv`, `policy_store.jsonl`)
- `models/` — `model_v1.pkl`, `model_v2.pkl`, `segmenter.pkl`, `ticket_tfidf_v1.pkl`, `ticket_mlp_v1.pt`, `model_registry.md`
- `prompts/` — `system_prompt.md`
- `src/` — `generate_data.py`, `data.py`, `features.py`, `segments.py`, `train.py`, `predict.py`, `text.py`, `rag.py`, `llm.py`, `tools.py`, `memory.py`, `agent.py`
- `docs/` — `data_audit.md`, `eda_findings.md`, `modelling_report.md`, `text_report.md`, `rag_report.md`, `agent_report.md`, `api_log.md`
- `notebooks/` — optional exploration

# Versions used

- Python 3.14.7
- fastapi 0.168.4
- joblib 1.6.0
- nltk 3.10.4
- numpy 2.5.1
- pandas 3.1.2
- pydantic 2.14.4
- scikit-learn 1.10.0
- sentence-transformers 6.3.0
- tabulate 0.10.0
- torch 2.15.0
- uvicorn 0.58.0
- xgboost 3.4.1
