"""End-to-end CLI pipeline for training and evaluating sentiment models."""

import argparse

import pandas as pd

from src.config import PROCESSED_DATA_PATH
from src.evaluate import evaluate_artifacts
from src.train import run_training


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate product review sentiment model.")
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Optional path to a Kaggle Amazon Product Reviews CSV file.",
    )
    args = parser.parse_args()

    print("1/2 Running preprocessing, TF-IDF vectorization, and model training...")
    artifacts = run_training(data_path=args.data)

    print("2/2 Evaluating best model and generating reports & charts...")
    full_df = pd.read_csv(PROCESSED_DATA_PATH)
    metrics = evaluate_artifacts(artifacts, full_df=full_df)

    print("\n=== Training & Evaluation Complete ===")
    print(f"Best model       : {metrics['best_model']}")
    print(f"Test Accuracy    : {metrics['accuracy']:.4f}")
    print(f"Test F1 (Macro)  : {metrics['f1_macro']:.4f}")
    print(f"Test F1 (Weighted): {metrics['f1_weighted']:.4f}")
    print(f"Misclassified    : {metrics['num_misclassified']} / {metrics['num_test_samples']}")


if __name__ == "__main__":
    main()
