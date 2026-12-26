"""Unit tests for Part 2: TF-IDF feature extraction."""

from pathlib import Path

import numpy as np

from src.features import (
    build_tfidf_vectorizer,
    fit_transform_texts,
    load_vectorizer,
    save_vectorizer,
)


def test_fit_transform_produces_sparse_matrix_with_bigrams():
    corpus = [
        "great product fast shipping",
        "not good poor quality",
        "great product not bad",
        "average quality fast delivery",
    ]
    vec = build_tfidf_vectorizer(max_features=100, ngram_range=(1, 2), min_df=1)
    fitted, X = fit_transform_texts(corpus, vec)

    assert X.shape[0] == len(corpus)
    assert X.shape[1] > 0
    assert (X.data >= 0).all()
    assert "great product" in fitted.get_feature_names_out()


def test_save_and_load_vectorizer_roundtrip(tmp_path: Path):
    corpus = ["love this product", "hate this product", "product is okay"]
    vec = build_tfidf_vectorizer(min_df=1)
    fitted, X_orig = fit_transform_texts(corpus, vec)

    path = save_vectorizer(fitted, tmp_path / "vec.joblib")
    loaded = load_vectorizer(path)
    X_loaded = loaded.transform(corpus)

    assert np.allclose(X_orig.toarray(), X_loaded.toarray())
