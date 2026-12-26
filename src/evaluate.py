"""Model evaluation, visualizations, and misclassified-review error analysis."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.config import (  # noqa: E402
    CONFUSION_MATRIX_PATH,
    METRICS_PATH,
    MISCLASSIFIED_PATH,
    MODEL_COMPARISON_PATH,
    SENTIMENT_DIST_PATH,
    SENTIMENT_LABELS,
    ensure_directories,
)


def plot_confusion_matrix(
    y_true,
    y_pred,
    output_path: str | Path = CONFUSION_MATRIX_PATH,
    title: str = "Confusion Matrix — Best Sentiment Model",
) -> Path:
    """Render and save a labeled confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred, labels=SENTIMENT_LABELS)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=SENTIMENT_LABELS,
        yticklabels=SENTIMENT_LABELS,
        ax=ax,
    )
    ax.set_xlabel("Predicted Sentiment")
    ax.set_ylabel("True Sentiment")
    ax.set_title(title)
    plt.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_model_comparison(
    comparison: dict,
    output_path: str | Path = MODEL_COMPARISON_PATH,
) -> Path:
    """Render a grouped bar chart comparing candidate models."""
    rows = []
    for model_name, scores in comparison.items():
        rows.append(
            {
                "Model": model_name,
                "Accuracy": scores["test_accuracy"],
                "F1 (Macro)": scores["test_f1_macro"],
                "F1 (Weighted)": scores["test_f1_weighted"],
            }
        )
    plot_df = pd.DataFrame(rows).melt(id_vars="Model", var_name="Metric", value_name="Score")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.barplot(data=plot_df, x="Model", y="Score", hue="Metric", palette="viridis", ax=ax)
    ax.set_ylim(0, 1.08)
    ax.set_title("Model Performance Comparison (Held-Out Test Set)")
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    plt.xticks(rotation=10)
    plt.legend(loc="lower right")
    plt.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_sentiment_distribution(
    df: pd.DataFrame,
    output_path: str | Path = SENTIMENT_DIST_PATH,
) -> Path:
    """Plot class distribution across negative, neutral, and positive reviews."""
    counts = df["sentiment"].value_counts().reindex(SENTIMENT_LABELS, fill_value=0)
    colors = ["#d9534f", "#f0ad4e", "#5cb85c"]

    fig, ax = plt.subplots(figsize=(6, 4.2))
    bars = ax.bar(counts.index, counts.values, color=colors)
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + max(counts.values) * 0.02,
            f"{int(height)}",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax.set_title("Review Sentiment Distribution")
    ax.set_ylabel("Number of Reviews")
    ax.set_xlabel("Sentiment Class")
    ax.set_ylim(0, max(counts.values) * 1.15)
    plt.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def extract_misclassified_reviews(
    test_df: pd.DataFrame,
    y_true,
    y_pred,
    y_proba: np.ndarray | None = None,
    classes: list[str] | None = None,
) -> pd.DataFrame:
    """Return a DataFrame of misclassified reviews ordered by prediction confidence."""
    analysis = test_df[["text", "rating", "category", "product_name"]].copy()
    analysis["true_sentiment"] = list(y_true)
    analysis["predicted_sentiment"] = list(y_pred)

    if y_proba is not None and classes is not None:
        class_list = list(classes)
        analysis["confidence"] = [
            round(float(probs[class_list.index(pred)]), 4)
            for probs, pred in zip(y_proba, y_pred)
        ]
    else:
        analysis["confidence"] = np.nan

    misclassified = analysis[analysis["true_sentiment"] != analysis["predicted_sentiment"]].copy()
    return misclassified.sort_values("confidence", ascending=False).reset_index(drop=True)


def evaluate_artifacts(artifacts: dict, full_df: pd.DataFrame | None = None) -> dict:
    """Compute evaluation metrics, save plots, and export misclassified reviews."""
    ensure_directories()
    model = artifacts["best_model"]
    X_test = artifacts["X_test"]
    y_test = artifacts["y_test"]
    test_df = artifacts["test_df"]

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None

    report_dict = classification_report(
        y_test,
        y_pred,
        labels=SENTIMENT_LABELS,
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "best_model": artifacts["best_name"],
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "f1_macro": round(float(f1_score(y_test, y_pred, average="macro")), 4),
        "f1_weighted": round(float(f1_score(y_test, y_pred, average="weighted")), 4),
        "classification_report": report_dict,
        "comparison": artifacts["comparison"],
    }

    misclassified_df = extract_misclassified_reviews(
        test_df=test_df,
        y_true=y_test,
        y_pred=y_pred,
        y_proba=y_proba,
        classes=getattr(model, "classes_", None),
    )
    metrics["num_misclassified"] = int(len(misclassified_df))
    metrics["num_test_samples"] = int(len(y_test))

    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    misclassified_df.to_csv(MISCLASSIFIED_PATH, index=False)

    plot_confusion_matrix(y_test, y_pred, CONFUSION_MATRIX_PATH)
    plot_model_comparison(artifacts["comparison"], MODEL_COMPARISON_PATH)
    if full_df is not None:
        plot_sentiment_distribution(full_df, SENTIMENT_DIST_PATH)

    return metrics
