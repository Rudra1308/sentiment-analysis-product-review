"""Unit tests for Part 4: evaluation metrics, plots, and error analysis."""

import pandas as pd

from src.evaluate import (
    extract_misclassified_reviews,
    plot_confusion_matrix,
    plot_model_comparison,
    plot_sentiment_distribution,
)


def test_extract_misclassified_reviews():
    test_df = pd.DataFrame(
        {
            "text": ["Great!", "Awful", "Okay I guess"],
            "rating": [5, 1, 3],
            "category": ["Books", "Books", "Electronics"],
            "product_name": ["A", "B", "C"],
        }
    )
    y_true = ["positive", "negative", "neutral"]
    y_pred = ["positive", "negative", "positive"]

    errors = extract_misclassified_reviews(test_df, y_true, y_pred)
    assert len(errors) == 1
    assert errors.iloc[0]["true_sentiment"] == "neutral"
    assert errors.iloc[0]["predicted_sentiment"] == "positive"


def test_plot_helpers_create_images(tmp_path):
    cm_path = plot_confusion_matrix(
        ["positive", "negative", "neutral"],
        ["positive", "neutral", "neutral"],
        tmp_path / "cm.png",
    )
    comp_path = plot_model_comparison(
        {
            "Naive Bayes": {"test_accuracy": 0.9, "test_f1_macro": 0.88, "test_f1_weighted": 0.9},
            "LogReg": {"test_accuracy": 0.93, "test_f1_macro": 0.92, "test_f1_weighted": 0.93},
        },
        tmp_path / "comp.png",
    )
    dist_path = plot_sentiment_distribution(
        pd.DataFrame({"sentiment": ["positive", "positive", "neutral", "negative"]}),
        tmp_path / "dist.png",
    )

    assert cm_path.exists() and cm_path.stat().st_size > 0
    assert comp_path.exists() and comp_path.stat().st_size > 0
    assert dist_path.exists() and dist_path.stat().st_size > 0
