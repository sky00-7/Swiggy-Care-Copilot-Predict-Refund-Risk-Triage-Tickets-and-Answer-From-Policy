# Overview

Swiggy Care Copilot is a local Python project for predicting refund risk, routing customer-care tickets, and answering questions from approved care-policy content. It uses a deterministic synthetic dataset so the project can be reproduced consistently.

# Setup

From the repository root, create and activate a virtual environment if desired, then install the pinned dependencies:

```powershell
python -m pip install -r requirements.txt
```

`tabulate` is included because Pandas uses it to generate the Markdown tables in the data-audit report.

# How to reproduce

Run these commands from the repository root, in order:

```powershell
python -m pip install -r requirements.txt
python src/generate_data.py
```

The second command recreates every generated raw-data artifact:

- `data/raw/orders.csv`
- `data/raw/tickets.csv`
- `data/raw/policies.md`

The source code, documentation templates, and application entry points are version-controlled repository files and are restored by cloning the repository.

# Repository layout

```text
.
├── README.md
├── requirements.txt
├── app.py
├── data/
│   ├── raw/             # Generated source data; immutable after generation
│   └── processed/       # Derived data only
├── notebooks/           # Optional exploration
├── src/
│   ├── generate_data.py # Deterministic synthetic data generator
│   ├── main.py          # Final local application entry point
│   ├── data.py
│   ├── features.py
│   ├── segments.py
│   ├── train.py
│   ├── predict.py
│   ├── text.py
│   ├── rag.py
│   ├── llm.py
│   ├── tools.py
│   ├── memory.py
│   └── agent.py
├── models/              # Serialized models and model registry
├── prompts/
└── docs/                # Task reports
```

# Versions used

- Python 3.14.7
- numpy 2.5.1
- pandas 3.1.2
- tabulate 0.10.0
