import math
import re
from pathlib import Path

import joblib
import nltk
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
TICKETS_PATH = ROOT / "data" / "raw" / "tickets.csv"
TFIDF_MODEL_PATH = ROOT / "models" / "ticket_tfidf_v1.pkl"
MLP_MODEL_PATH = ROOT / "models" / "ticket_mlp_v1.pt"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
TICKET_CATEGORIES = (
    "app_or_account",
    "food_quality",
    "late_delivery",
    "payment_failure",
    "refund_status",
    "wrong_or_missing_item",
)
_EMBEDDER_CACHE: dict[str, SentenceTransformer] = {}
_MLP_CACHE: dict[str, "TicketClassifierMLP"] = {}

URL_RE = re.compile(r"https?://\S+|www\.\S+")
ORDER_REF_RE = re.compile(r"(?:\border\s+)?#?\bord\d+\b")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#\w+")
NON_ALPHA_RE = re.compile(r"[^a-z\s]")

try:
    STOP_WORDS = frozenset(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    STOP_WORDS = frozenset(stopwords.words("english"))
_LEMMATIZER = WordNetLemmatizer()


def _to_wordnet_pos(treebank_tag: str) -> str:
    """Map a Penn Treebank POS tag to a WordNet POS constant."""
    if treebank_tag.startswith("V"):
        return wordnet.VERB
    if treebank_tag.startswith("J"):
        return wordnet.ADJ
    if treebank_tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


def clean_text(s: str) -> list[str]:
    """Lowercase, strip URLs/order refs/mentions/hashtags, remove punctuation/digits, and tokenise."""
    if s is None:
        return []
    text = str(s).lower()
    text = URL_RE.sub(" ", text)
    text = ORDER_REF_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = HASHTAG_RE.sub(" ", text)
    text = NON_ALPHA_RE.sub(" ", text)
    return text.split()


def preprocess(s: str) -> list[str]:
    """Clean text, remove English stop words, and lemmatize tokens."""
    tokens = [tok for tok in clean_text(s) if tok not in STOP_WORDS]
    if not tokens:
        return []
    try:
        tagged = nltk.pos_tag(tokens)
        return [_LEMMATIZER.lemmatize(tok, _to_wordnet_pos(tag)) for tok, tag in tagged]
    except LookupError:
        nltk.download("averaged_perceptron_tagger_eng", quiet=True)
        nltk.download("wordnet", quiet=True)
        tagged = nltk.pos_tag(tokens)
        return [_LEMMATIZER.lemmatize(tok, _to_wordnet_pos(tag)) for tok, tag in tagged]


def _join_tokens(texts, token_fn) -> list[str]:
    """Apply a tokenizer function to texts and join tokens with spaces."""
    return [" ".join(token_fn(text)) for text in texts]


def clean_documents(texts) -> list[str]:
    """Lightly clean raw strings (no stop-word removal or lemmatization) into strings."""
    return _join_tokens(texts, clean_text)


def preprocess_documents(texts) -> list[str]:
    """Preprocess an iterable of raw strings into space-joined token strings."""
    return _join_tokens(texts, preprocess)


def get_embedder(model_name: str = EMBEDDING_MODEL_NAME) -> SentenceTransformer:
    """Load and cache a SentenceTransformer model (offline-first when cached)."""
    if model_name not in _EMBEDDER_CACHE:
        try:
            _EMBEDDER_CACHE[model_name] = SentenceTransformer(model_name, local_files_only=True)
        except OSError:
            _EMBEDDER_CACHE[model_name] = SentenceTransformer(model_name)
    return _EMBEDDER_CACHE[model_name]


def encode_texts(texts, model_name: str = EMBEDDING_MODEL_NAME) -> np.ndarray:
    """Encode a string or sequence of strings into a 2D float32 embedding matrix."""
    items = [texts] if isinstance(texts, str) else list(texts)
    embeddings = np.asarray(
        get_embedder(model_name).encode(items, show_progress_bar=False),
        dtype=np.float32,
    )
    if embeddings.ndim == 1:
        embeddings = embeddings.reshape(1, -1)
    if model_name == EMBEDDING_MODEL_NAME:
        assert embeddings.shape[1] == EMBEDDING_DIM, (
            f"Expected {EMBEDDING_DIM} embedding columns, got {embeddings.shape[1]}"
        )
    return embeddings


def load_tickets(path: Path | str = TICKETS_PATH) -> pd.DataFrame:
    """Load the raw customer-care tickets dataset."""
    return pd.read_csv(path)


def build_bow_and_tfidf(texts):
    """Preprocess raw texts and fit Bag-of-Words and TF-IDF matrices."""
    preprocessed = preprocess_documents(texts)
    bow_vectorizer = CountVectorizer(lowercase=False, token_pattern=r"\S+")
    bow_matrix = bow_vectorizer.fit_transform(preprocessed)
    tfidf_vectorizer = TfidfVectorizer(lowercase=False, token_pattern=r"\S+")
    tfidf_matrix = tfidf_vectorizer.fit_transform(preprocessed)
    return bow_vectorizer, bow_matrix, tfidf_vectorizer, tfidf_matrix


def matrix_zero_percentage(matrix) -> float:
    """Return the percentage of zero entries in a 2D sparse matrix."""
    rows, cols = matrix.shape
    total = rows * cols
    if total == 0:
        return 0.0
    return 100.0 * (1.0 - matrix.nnz / total)


def _as_tokens(doc) -> list[str]:
    """Return a document as a list of string tokens."""
    return doc.split() if isinstance(doc, str) else list(doc)


def _tfidf_components(corpus, doc_index: int, term: str) -> tuple[int, int, float, float, float]:
    """Compute (term_count, doc_freq, tf, idf_log10, tfidf) for a term in corpus[doc_index]."""
    tokens = _as_tokens(corpus[doc_index])
    if not tokens:
        return 0, 0, 0.0, 0.0, 0.0
    term_count = tokens.count(term)
    if term_count == 0:
        return 0, 0, 0.0, 0.0, 0.0
    tf = term_count / len(tokens)
    doc_freq = sum(1 for doc in corpus if term in set(_as_tokens(doc)))
    if doc_freq == 0:
        return term_count, 0, tf, 0.0, 0.0
    idf = math.log10(len(corpus) / doc_freq)
    return term_count, doc_freq, tf, idf, tf * idf


def tfidf_manual(corpus, doc_index: int, term: str) -> float:
    """Compute manual TF * log10(N / df) for a term in corpus[doc_index]."""
    return _tfidf_components(corpus, doc_index, term)[-1]


def split_tickets(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Split ticket texts and categories into stratified train and test sets."""
    return train_test_split(
        df["ticket_text"],
        df["category"],
        test_size=test_size,
        random_state=random_state,
        stratify=df["category"],
    )


def train_tfidf_classifier(
    x_train, y_train, model_path: Path | str = TFIDF_MODEL_PATH
) -> Pipeline:
    """Fit a TF-IDF + Logistic Regression pipeline on training tickets only and save it."""
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=False, token_pattern=r"\S+")),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    pipeline.fit(preprocess_documents(x_train), y_train)
    out_path = Path(model_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, out_path)
    return pipeline


def evaluate_ticket_classifier(y_true, y_pred, labels=None):
    """Compute per-class precision/recall/F1, macro-F1, and confusion matrix DataFrames."""
    if labels is None:
        labels = sorted(pd.unique(y_true))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    metrics_df = pd.DataFrame({
        "Category": labels,
        "Precision": [round(float(p), 4) for p in precision],
        "Recall": [round(float(r), 4) for r in recall],
        "F1": [round(float(f), 4) for f in f1],
        "Support": [int(s) for s in support],
    })
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_df = pd.DataFrame(
        cm,
        index=[f"Actual: {lbl}" for lbl in labels],
        columns=[f"Pred: {lbl}" for lbl in labels],
    )
    return metrics_df, macro_f1, cm_df


def load_tfidf_classifier(model_path: Path | str = TFIDF_MODEL_PATH) -> Pipeline:
    """Load the saved TF-IDF + Logistic Regression ticket classifier."""
    return joblib.load(model_path)


def predict_ticket_tfidf(text: str, model: Pipeline | None = None) -> str:
    """Preprocess an incoming message and predict its ticket category."""
    clf = model if model is not None else load_tfidf_classifier()
    prepared = preprocess_documents([text])
    return str(clf.predict(prepared)[0])


class TicketClassifierMLP(nn.Module):
    """Two-layer ReLU + Dropout neural network mapping 384-dim embeddings to 6 ticket classes."""

    def __init__(
        self,
        input_dim: int = EMBEDDING_DIM,
        hidden_dim: int = 128,
        num_classes: int = len(TICKET_CATEGORIES),
        dropout: float = 0.3,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute raw class logits for a batch of embeddings."""
        return self.net(x)


def train_mlp_classifier(
    x_train,
    y_train,
    labels: tuple[str, ...] = TICKET_CATEGORIES,
    epochs: int = 120,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    dropout: float = 0.3,
    seed: int = 42,
    model_path: Path | str = MLP_MODEL_PATH,
):
    """Encode lightly cleaned training tickets, train the PyTorch MLP, and save weights."""
    torch.manual_seed(seed)
    label_to_idx = {label: idx for idx, label in enumerate(labels)}

    x_emb = encode_texts(clean_documents(x_train))
    assert x_emb.shape[1] == EMBEDDING_DIM
    x_tensor = torch.tensor(x_emb, dtype=torch.float32)
    y_tensor = torch.tensor([label_to_idx[y] for y in y_train], dtype=torch.long)

    model = TicketClassifierMLP(
        input_dim=x_emb.shape[1],
        hidden_dim=128,
        num_classes=len(labels),
        dropout=dropout,
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    loss_history = []
    model.train()
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        logits = model(x_tensor)
        loss = criterion(logits, y_tensor)
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            loss_history.append({"Epoch": epoch, "Training Loss": round(float(loss.item()), 4)})

    out_path = Path(model_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_path)
    return model, loss_history


def load_mlp_classifier(model_path: Path | str = MLP_MODEL_PATH) -> TicketClassifierMLP:
    """Load saved PyTorch MLP weights in evaluation mode."""
    model = TicketClassifierMLP()
    state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def _get_cached_mlp(model_path: Path | str = MLP_MODEL_PATH) -> TicketClassifierMLP:
    """Load and cache saved PyTorch MLP weights in evaluation mode."""
    key = str(Path(model_path).resolve())
    if key not in _MLP_CACHE:
        _MLP_CACHE[key] = load_mlp_classifier(model_path)
    return _MLP_CACHE[key]


def _predict_mlp_probs(texts, model: TicketClassifierMLP | None = None) -> torch.Tensor:
    """Lightly clean, encode, and compute softmax class probabilities in evaluation mode."""
    clf = model if model is not None else _get_cached_mlp()
    clf.eval()
    emb = encode_texts(clean_documents(texts))
    with torch.no_grad():
        logits = clf(torch.tensor(emb, dtype=torch.float32))
        return torch.softmax(logits, dim=1)


def predict_mlp_batch(texts, model: TicketClassifierMLP | None = None, labels: tuple[str, ...] = TICKET_CATEGORIES) -> list[str]:
    """Lightly clean and encode texts, then predict category labels in evaluation mode."""
    probs = _predict_mlp_probs(texts, model=model)
    return [labels[idx] for idx in probs.argmax(dim=1).tolist()]


def classify_ticket(
    text: str,
    model: TicketClassifierMLP | None = None,
    labels: tuple[str, ...] = TICKET_CATEGORIES,
) -> tuple[str, float]:
    """Classify an incoming message using the chosen Classifier 2 MLP, returning (category, confidence)."""
    probs = _predict_mlp_probs([text], model=model)[0]
    best_idx = int(probs.argmax().item())
    return str(labels[best_idx]), float(probs[best_idx].item())


def predict_ticket_mlp(text: str, model: TicketClassifierMLP | None = None) -> str:
    """Predict a single incoming ticket category using the PyTorch MLP."""
    return classify_ticket(text, model=model)[0]


# this code print five original tickets alongside their clean_text and preprocess outputs
'''
tickets_df = load_tickets()
sample_rows = []
for tid in ["T0261", "T0814", "T0695", "T0161", "T0555"]:
    raw = tickets_df.loc[tickets_df["ticket_id"] == tid, "ticket_text"].iloc[0]
    sample_rows.append({
        "Ticket ID": tid,
        "Original Ticket": raw,
        "Cleaned (clean_text)": " ".join(clean_text(raw)),
        "Preprocessed (preprocess)": " ".join(preprocess(raw)),
    })
print(pd.DataFrame(sample_rows).to_markdown(index=False))
'''

# this code print three corpus words comparing lemmatization (chosen) vs Porter stemming
'''
from nltk.stem import PorterStemmer
stemmer = PorterStemmer()
comparison_rows = [
    {"Corpus Word": "delivery", "Ticket": "T0130", "Lemmatization": "delivery", "Stemming (Porter)": stemmer.stem("delivery")},
    {"Corpus Word": "vegetables", "Ticket": "T0610", "Lemmatization": "vegetable", "Stemming (Porter)": stemmer.stem("vegetables")},
    {"Corpus Word": "awful", "Ticket": "T0720", "Lemmatization": "awful", "Stemming (Porter)": stemmer.stem("awful")},
]
print(pd.DataFrame(comparison_rows).to_markdown(index=False))
'''

# this code print BoW and TF-IDF matrix vocabulary size, shapes, and zero-cell percentages
'''
tickets_df = load_tickets()
bow_vec, bow_mat, tfidf_vec, tfidf_mat = build_bow_and_tfidf(tickets_df["ticket_text"])
matrix_rows = [
    {"Representation": "Bag of Words", "Vocabulary Size": len(bow_vec.vocabulary_), "Matrix Shape": str(bow_mat.shape), "Non-Zero Cells": bow_mat.nnz, "Zero Cells (%)": f"{matrix_zero_percentage(bow_mat):.2f}%"},
    {"Representation": "TF-IDF", "Vocabulary Size": len(tfidf_vec.vocabulary_), "Matrix Shape": str(tfidf_mat.shape), "Non-Zero Cells": tfidf_mat.nnz, "Zero Cells (%)": f"{matrix_zero_percentage(tfidf_mat):.2f}%"},
]
print(pd.DataFrame(matrix_rows).to_markdown(index=False))
'''

# this code print manual base-10 TF-IDF arithmetic for refund and top-5 terms on ticket T0630 (index 279)
'''
tickets_df = load_tickets()
corpus_tokens = [preprocess(t) for t in tickets_df["ticket_text"]]
doc_idx = 279
top5_rows = []
for term in set(corpus_tokens[doc_idx]):
    cnt, df_t, tf_t, idf_t, score = _tfidf_components(corpus_tokens, doc_idx, term)
    top5_rows.append({"Term": term, "Count": cnt, "Doc Freq": df_t, "TF": round(tf_t, 6), "IDF (log10)": round(idf_t, 6), "TF-IDF": round(score, 6)})
print(pd.DataFrame(top5_rows).sort_values(["TF-IDF", "Term"], ascending=[False, True]).head(5).to_markdown(index=False))
'''

# this code print the count of tickets per category (class balance)
'''
tickets_df = load_tickets()
print(tickets_df["category"].value_counts().reset_index(name="count").to_markdown(index=False))
'''

# this code print Classifier 1 (TF-IDF + Logistic Regression) per-class metrics, macro-F1, and 6x6 confusion matrix, and save models/ticket_tfidf_v1.pkl
'''
tickets_df = load_tickets()
x_train, x_test, y_train, y_test = split_tickets(tickets_df)
clf_v1 = train_tfidf_classifier(x_train, y_train)
y_pred = clf_v1.predict(preprocess_documents(x_test))
labels = sorted(tickets_df["category"].unique())
metrics_df, macro_f1, cm_df = evaluate_ticket_classifier(y_test, y_pred, labels=labels)
print(metrics_df.to_markdown(index=False))
print(f"Macro-F1: {macro_f1:.4f}")
print(cm_df.to_markdown())
'''

# this code print Classifier 2 (all-MiniLM-L6-v2 embeddings + PyTorch MLP) training loss every 10 epochs, train-vs-test metrics, macro-F1, and 6x6 confusion matrix, and save models/ticket_mlp_v1.pt
'''
tickets_df = load_tickets()
all_embeddings = encode_texts(clean_documents(tickets_df["ticket_text"]))
assert all_embeddings.shape == (len(tickets_df), 384)
x_train, x_test, y_train, y_test = split_tickets(tickets_df)
mlp_v1, loss_history = train_mlp_classifier(x_train, y_train)
y_pred_train_mlp = predict_mlp_batch(x_train, model=mlp_v1)
y_pred_mlp = predict_mlp_batch(x_test, model=mlp_v1)
_, train_macro_f1_mlp, _ = evaluate_ticket_classifier(y_train, y_pred_train_mlp, labels=list(TICKET_CATEGORIES))
metrics_mlp_df, macro_f1_mlp, cm_mlp_df = evaluate_ticket_classifier(y_test, y_pred_mlp, labels=list(TICKET_CATEGORIES))
print(pd.DataFrame(loss_history).to_markdown(index=False))
print(metrics_mlp_df.to_markdown(index=False))
print(f"Train Macro-F1: {train_macro_f1_mlp:.4f} | Test Macro-F1: {macro_f1_mlp:.4f}")
print(cm_mlp_df.to_markdown())
'''

# this code print Classifier 1 vs Classifier 2 comparison table and all Classifier 2 test misclassifications
'''
tickets_df = load_tickets()
_, x_test, _, y_test = split_tickets(tickets_df)
labels = list(TICKET_CATEGORIES)

clf1 = load_tfidf_classifier()
pred1 = clf1.predict(preprocess_documents(x_test))
m1, mf1_1, _ = evaluate_ticket_classifier(y_test, pred1, labels=labels)

mlp = load_mlp_classifier()
pred2 = predict_mlp_batch(x_test, model=mlp, labels=TICKET_CATEGORIES)
m2, mf1_2, _ = evaluate_ticket_classifier(y_test, pred2, labels=labels)

comp_df = pd.DataFrame({
    "Metric / Category": labels + ["Macro-F1"],
    "Classifier 1 (TF-IDF + LR)": m1["F1"].tolist() + [round(mf1_1, 4)],
    "Classifier 2 (MiniLM + MLP)": m2["F1"].tolist() + [round(mf1_2, 4)],
})
print(comp_df.to_markdown(index=False))

err_rows = [
    {
        "Ticket ID": tickets_df.loc[idx, "ticket_id"],
        "Ticket Text": txt,
        "True Category": yt,
        "Predicted Category": yp,
        "Classifier": "Classifier 2 (MiniLM + MLP)",
    }
    for idx, txt, yt, yp in zip(x_test.index, x_test, y_test, pred2)
    if yt != yp
]
print(pd.DataFrame(err_rows).to_markdown(index=False))
'''
