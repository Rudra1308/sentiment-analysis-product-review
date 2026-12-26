"""Centralized configuration for paths, labels, and model parameters."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"

SAMPLE_DATA_PATH = DATA_DIR / "sample_amazon_reviews.csv"
PROCESSED_DATA_PATH = DATA_DIR / "processed_reviews.csv"

VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"
MODEL_PATH = MODELS_DIR / "best_sentiment_model.joblib"
MODEL_META_PATH = MODELS_DIR / "model_metadata.json"

METRICS_PATH = REPORTS_DIR / "metrics.json"
MISCLASSIFIED_PATH = REPORTS_DIR / "misclassified_reviews.csv"
CONFUSION_MATRIX_PATH = REPORTS_DIR / "confusion_matrix.png"
MODEL_COMPARISON_PATH = REPORTS_DIR / "model_comparison.png"
SENTIMENT_DIST_PATH = REPORTS_DIR / "sentiment_distribution.png"

SENTIMENT_LABELS = ["negative", "neutral", "positive"]
RANDOM_STATE = 42
TEST_SIZE = 0.2


def ensure_directories() -> None:
    """Create required project directories if they do not exist."""
    for directory in (DATA_DIR, MODELS_DIR, REPORTS_DIR, NOTEBOOKS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
