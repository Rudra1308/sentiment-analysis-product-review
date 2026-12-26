"""Model definitions, cross-validation comparison, and training pipeline."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from src.config import (
    MODEL_META_PATH,
    MODEL_PATH,
    PROCESSED_DATA_PATH,
    RANDOM_STATE,
    SAMPLE_DATA_PATH,
    TEST_SIZE,
    VECTORIZER_PATH,
    ensure_directories,
)
from src.data_loader import generate_sample_dataset, load_reviews_csv
from src.features import build_tfidf_vectorizer, save_vectorizer
from src.preprocess import preprocess_dataframe


def get_candidate_models() -> dict:
    """Return candidate sentiment classifiers supporting predict_proba."""
    return {
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.5),
        "Logistic Regression": LogisticRegression(
            alpha=0.5,
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Linear SVM (Calibrated)": CalibratedClassifierCV(
            LinearSVC(class_weight="balanced", random_state=RANDOM_STATE),
            cv=3,
        ),
    }


def train_and_select_best(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> dict:
    """Split data, fit TF-IDF without leakage, compare models, and return artifacts."""
    X_train_text, X_test_text, y_train, y_test, idx_train, idx_test = train_test_split(
        df["clean_text"],
        df["sentiment"],
        df.index,
        test_size=test_size,
        stratify=df["sentiment"],
        random_state=random_state,
    )

    vectorizer = build_tfidf_vectorizer()
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    results = {}
    fitted_models = {}

    for name, model in get_candidate_models().items():
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1_macro")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        results[name] = {
            "cv_f1_macro_mean": round(float(cv_scores.mean()), 4),
            "cv_f1_macro_std": round(float(cv_scores.std()), 4),
            "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "test_f1_macro": round(float(f1_score(y_test, y_pred, average="macro")), 4),
            "test_f1_weighted": round(float(f1_score(y_test, y_pred, average="weighted")), 4),
        }
        fitted_models[name] = model

    best_name = max(results, key=lambda n: results[n]["test_f1_macro"])
    best_model = fitted_models[best_name]

    return {
        "best_name": best_name,
        "best_model": best_model,
        "vectorizer": vectorizer,
        "comparison": results,
        "X_test": X_test,
        "y_test": y_test,
        "test_df": df.loc[idx_test].copy(),
        "train_size": int(len(idx_train)),
        "test_size": int(len(idx_test)),
    }


def save_training_artifacts(artifacts: dict) -> None:
    """Persist trained model, TF-IDF vectorizer, and metadata JSON."""
    ensure_directories()
    joblib.dump(artifacts["best_model"], MODEL_PATH)
    save_vectorizer(artifacts["vectorizer"], VECTORIZER_PATH)

    metadata = {
        "best_model": artifacts["best_name"],
        "comparison": artifacts["comparison"],
        "train_size": artifacts["train_size"],
        "test_size": artifacts["test_size"],
        "vocab_size": int(len(artifacts["vectorizer"].vocabulary_)),
    }
    MODEL_META_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def run_training(data_path: str | Path | None = None) -> dict:
    """Load data (generating sample data if missing), preprocess, train, and save."""
    ensure_directories()
    path = Path(data_path) if data_path else SAMPLE_DATA_PATH
    if not path.exists():
        if data_path is not None:
            raise FileNotFoundError(f"Dataset not found: {path}")
        generate_sample_dataset(path)

    raw_df = load_reviews_csv(path)
    processed_df = preprocess_dataframe(raw_df, text_col="text")
    processed_df.to_csv(PROCESSED_DATA_PATH, index=False)

    artifacts = train_and_select_best(processed_df)
    save_training_artifacts(artifacts)
    return artifacts
