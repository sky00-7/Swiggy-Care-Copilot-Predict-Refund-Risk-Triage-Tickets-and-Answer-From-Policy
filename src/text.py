import math
import re
import nltk
import pandas as pd
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

URL_RE = re.compile(r"https?://\S+|www\.\S+")
ORDER_REF_RE = re.compile(r"(?:\border\s+)?#?\bord\d+\b")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#\w+")
NON_ALPHA_RE = re.compile(r"[^a-z\s]")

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
    tagged = nltk.pos_tag(tokens)
    return [_LEMMATIZER.lemmatize(tok, _to_wordnet_pos(tag)) for tok, tag in tagged]


def build_bow_and_tfidf(texts):
    """Preprocess raw texts and fit Bag-of-Words and TF-IDF matrices."""
    preprocessed = [" ".join(preprocess(text)) for text in texts]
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


def tfidf_manual(corpus, doc_index: int, term: str) -> float:
    """Compute manual TF * log10(N / df) for a term in corpus[doc_index]."""
    tokens = _as_tokens(corpus[doc_index])
    if not tokens:
        return 0.0
    term_count = tokens.count(term)
    if term_count == 0:
        return 0.0
    tf = term_count / len(tokens)
    doc_freq = sum(1 for doc in corpus if term in set(_as_tokens(doc)))
    if doc_freq == 0:
        return 0.0
    idf = math.log10(len(corpus) / doc_freq)
    return tf * idf

'''
# this code print the count of tickets per category (class balance)
tickets_df = pd.read_csv("data/raw/tickets.csv")
print(tickets_df["category"].value_counts().reset_index(name="count").to_markdown(index=False))
'''
