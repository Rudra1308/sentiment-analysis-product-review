"""TF-IDF feature extraction utilities."""

from pathlib import Path

import joblib
from scipy.sparse import spmatrix
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import VECTORIZER_PATH, ensure_directories


def build_tfidf_vectorizer(
    max_features: int = 5000,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 2,
    max_df: float = 0.95,
) -> TfidfVectorizer:
    """Create a configured TF-IDF vectorizer for product review text."""
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        sublinear_tf=True,
    )


def fit_transform_texts(
    texts,
    vectorizer: TfidfVectorizer | None = None,
) -> tuple[TfidfVectorizer, spmatrix]:
    """Fit a TF-IDF vectorizer on training texts and return the sparse feature matrix."""
    vec = vectorizer if vectorizer is not None else build_tfidf_vectorizer()
    matrix = vec.fit_transform(texts)
    return vec, matrix


def save_vectorizer(
    vectorizer: TfidfVectorizer,
    path: str | Path = VECTORIZER_PATH,
) -> Path:
    """Persist a fitted TF-IDF vectorizer to disk."""
    ensure_directories()
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, out_path)
    return out_path


def load_vectorizer(path: str | Path = VECTORIZER_PATH) -> TfidfVectorizer:
    """Load a persisted TF-IDF vectorizer from disk."""
    return joblib.load(path)
