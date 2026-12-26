"""Unit tests for Part 5: linear model explainability helpers."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.explain import explain_prediction_tokens, get_top_class_features


def _fit_tiny_model():
    texts = [
        "love great amazing product",
        "excellent quality very happy",
        "terrible broken worst product",
        "awful cheap waste money",
        "okay average nothing special",
        "decent works basic job",
    ]
    labels = ["positive", "positive", "negative", "negative", "neutral", "neutral"]
    vec = TfidfVectorizer(ngram_range=(1, 2))
    X = vec.fit_transform(texts)
    model = LogisticRegression(alpha=0.5, max_iter=500).fit(X, labels)
    return model, vec


def test_get_top_class_features_returns_ranked_terms():
    model, vec = _fit_tiny_model()
    top_pos = get_top_class_features(model, vec, "positive", top_n=5)
    assert len(top_pos) == 5
    assert list(top_pos.columns) == ["feature", "weight"]
    assert top_pos["weight"].is_monotonic_decreasing


def test_explain_prediction_tokens_highlights_active_terms():
    model, vec = _fit_tiny_model()
    row = vec.transform(["love great quality"])
    exp = explain_prediction_tokens(model, vec, row, "positive", top_k=5)
    assert len(exp) > 0
    assert set(exp.columns) == {"feature", "contribution", "tfidf"}
    assert "love" in exp["feature"].tolist()
