"""Unit tests for Part 3: model training and selection."""

from src.data_loader import generate_sample_dataset, load_reviews_csv
from src.preprocess import preprocess_dataframe
from src.train import get_candidate_models, train_and_select_best


def test_candidate_models_all_present():
    models = get_candidate_models()
    assert len(models) == 3
    assert "Multinomial Naive Bayes" in models
    assert "Logistic Regression" in models
    assert "Linear SVM (Calibrated)" in models


def test_train_and_select_best_returns_strong_model(tmp_path):
    csv_path = tmp_path / "sample.csv"
    generate_sample_dataset(csv_path, n_samples=300, seed=42)
    df = preprocess_dataframe(load_reviews_csv(csv_path))

    artifacts = train_and_select_best(df, test_size=0.2, random_state=42)
    best_name = artifacts["best_name"]
    best_metrics = artifacts["comparison"][best_name]

    assert best_name in artifacts["comparison"]
    assert best_metrics["test_accuracy"] >= 0.75
    assert best_metrics["test_f1_macro"] >= 0.70
    assert hasattr(artifacts["best_model"], "predict_proba")
