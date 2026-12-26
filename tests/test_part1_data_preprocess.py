"""Unit tests for Part 1: data loading and text preprocessing."""

from pathlib import Path

import pandas as pd
import pytest

from src.data_loader import generate_sample_dataset, load_reviews_csv, rating_to_sentiment
from src.preprocess import clean_text, preprocess_dataframe, preprocess_text


def test_rating_to_sentiment():
    assert rating_to_sentiment(1) == "negative"
    assert rating_to_sentiment(2) == "negative"
    assert rating_to_sentiment(3) == "neutral"
    assert rating_to_sentiment(4) == "positive"
    assert rating_to_sentiment(5) == "positive"


def test_generate_and_load_sample_dataset(tmp_path: Path):
    sample_path = tmp_path / "sample.csv"
    generate_sample_dataset(sample_path, n_samples=120, seed=7)
    df = load_reviews_csv(sample_path)

    assert len(df) == 120
    for col in ("text", "rating", "sentiment", "review_date", "category", "product_name"):
        assert col in df.columns
    assert set(df["sentiment"].unique()).issubset({"negative", "neutral", "positive"})


def test_load_kaggle_amazon_fine_food_schema(tmp_path: Path):
    csv_path = tmp_path / "fine_food.csv"
    pd.DataFrame(
        {
            "Text": ["Great product!", "Terrible quality", "It is okay"],
            "Score": [5, 1, 3],
            "Time": ["2024-01-01T00:00:00Z", "2024-01-02T00:00:00Z", "2024-01-03T00:00:00Z"],
        }
    ).to_csv(csv_path, index=False)

    df = load_reviews_csv(csv_path)
    assert list(df["sentiment"]) == ["positive", "negative", "neutral"]
    assert df["review_date"].notna().all()
    assert df["review_date"].dt.tz is None


def test_load_invalid_schema_raises(tmp_path: Path):
    csv_path = tmp_path / "bad.csv"
    pd.DataFrame({"foo": [1, 2], "bar": [3, 4]}).to_csv(csv_path, index=False)
    with pytest.raises(ValueError):
        load_reviews_csv(csv_path)


def test_clean_and_preprocess_preserves_negation():
    raw = "<b>Don't</b> buy this! Check https://example.com — it's NOT good."
    cleaned = clean_text(raw)
    assert "not" in cleaned
    assert "<b>" not in cleaned
    assert "https" not in cleaned

    processed = preprocess_text(raw)
    assert "not" in processed.split()


def test_preprocess_dataframe_drops_empty():
    df = pd.DataFrame({"text": ["Love this product!", "123 !!!", "   "], "rating": [5, 3, 1]})
    out = preprocess_dataframe(df)
    assert len(out) == 1
    assert "clean_text" in out.columns
