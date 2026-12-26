"""Model explainability helpers for linear/probabilistic TF-IDF sentiment models."""

import numpy as np
import pandas as pd


def _get_class_weights(model, classes: list[str], target_class: str) -> np.ndarray | None:
    """Extract per-feature linear weights for a target class when available."""
    class_idx = classes.index(target_class)

    if hasattr(model, "coef_"):
        coef = np.asarray(model.coef_)
        return coef[class_idx]

    if hasattr(model, "feature_log_prob_"):
        log_prob = np.asarray(model.feature_log_prob_)
        return log_prob[class_idx] - log_prob.mean(axis=0)

    # CalibratedClassifierCV stores fold estimators under calibrated_classifiers_
    if hasattr(model, "calibrated_classifiers_") and model.calibrated_classifiers_:
        fold_coefs = []
        for cc in model.calibrated_classifiers_:
            est = getattr(cc, "estimator", None)
            if est is not None and hasattr(est, "coef_"):
                fold_coefs.append(np.asarray(est.coef_)[class_idx])
        if fold_coefs:
            return np.mean(fold_coefs, axis=0)

    return None


def get_top_class_features(
    model,
    vectorizer,
    sentiment_class: str,
    top_n: int = 12,
) -> pd.DataFrame:
    """Return top weighted unigrams/bigrams pushing predictions toward a class."""
    classes = list(model.classes_)
    if sentiment_class not in classes:
        return pd.DataFrame(columns=["feature", "weight"])

    weights = _get_class_weights(model, classes, sentiment_class)
    if weights is None:
        return pd.DataFrame(columns=["feature", "weight"])

    features = vectorizer.get_feature_names_out()
    top_idx = np.argsort(weights)[::-1][:top_n]
    return pd.DataFrame(
        {
            "feature": features[top_idx],
            "weight": np.round(weights[top_idx], 4),
        }
    )


def explain_prediction_tokens(
    model,
    vectorizer,
    tfidf_row,
    predicted_class: str,
    top_k: int = 10,
) -> pd.DataFrame:
    """Compute token-level TF-IDF × coefficient contributions for one review."""
    classes = list(model.classes_)
    if predicted_class not in classes:
        return pd.DataFrame(columns=["feature", "contribution", "tfidf"])

    weights = _get_class_weights(model, classes, predicted_class)
    if weights is None:
        return pd.DataFrame(columns=["feature", "contribution", "tfidf"])

    row_dense = tfidf_row.toarray().ravel()
    nonzero = np.flatnonzero(row_dense)
    if len(nonzero) == 0:
        return pd.DataFrame(columns=["feature", "contribution", "tfidf"])

    features = vectorizer.get_feature_names_out()
    contributions = row_dense[nonzero] * weights[nonzero]
    order = np.argsort(np.abs(contributions))[::-1][:top_k]

    df = pd.DataFrame(
        {
            "feature": features[nonzero[order]],
            "contribution": np.round(contributions[order], 4),
            "tfidf": np.round(row_dense[nonzero[order]], 4),
        }
    )
    return df.sort_values("contribution", ascending=True).reset_index(drop=True)
