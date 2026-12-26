"""Interactive Streamlit dashboard for product review sentiment analysis."""

import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.config import (
    METRICS_PATH,
    MISCLASSIFIED_PATH,
    MODEL_META_PATH,
    MODEL_PATH,
    PROCESSED_DATA_PATH,
    SENTIMENT_LABELS,
    VECTORIZER_PATH,
)
from src.explain import explain_prediction_tokens, get_top_class_features
from src.preprocess import preprocess_text

SENTIMENT_COLORS = {
    "positive": "#0F9D8A",
    "neutral": "#E2A00F",
    "negative": "#E5484D",
}

PRESET_REVIEWS = {
    "Positive praise": "Battery life lasts all week and the screen is razor sharp. Best tablet I have owned at this price.",
    "Mixed / neutral": "It works fine for reading and casual browsing, though the speakers feel weak and charging is slow.",
    "Sarcastic negative": "Yeah right, 'premium build' — stopped turning on after one afternoon. Complete waste of money.",
    "Negation test": "I thought I would hate it based on the reviews, but I am not disappointed at all. Works wonderfully!",
}

st.set_page_config(
    page_title="Sentiment lens — product review analytics",
    page_icon=":material/analytics:",
    layout="wide",
)


@st.cache_resource
def load_model_and_vectorizer():
    """Load the persisted best sentiment model and TF-IDF vectorizer."""
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        return None, None
    return joblib.load(MODEL_PATH), joblib.load(VECTORIZER_PATH)


@st.cache_data
def load_dashboard_data():
    """Load processed reviews, evaluation metrics, metadata, and error analysis."""
    reviews_df = pd.read_csv(PROCESSED_DATA_PATH) if PROCESSED_DATA_PATH.exists() else None
    if reviews_df is not None and "review_date" in reviews_df.columns:
        reviews_df["review_date"] = pd.to_datetime(
            reviews_df["review_date"], errors="coerce", utc=True
        ).dt.tz_localize(None)

    metrics = (
        json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else None
    )
    meta = (
        json.loads(MODEL_META_PATH.read_text(encoding="utf-8"))
        if MODEL_META_PATH.exists()
        else None
    )
    errors_df = pd.read_csv(MISCLASSIFIED_PATH) if MISCLASSIFIED_PATH.exists() else None
    return reviews_df, metrics, meta, errors_df


def _sentiment_badge(label: str) -> str:
    """Return a clean inline Streamlit badge for a sentiment label."""
    if label == "positive":
        return ":green-badge[Positive]"
    if label == "neutral":
        return ":orange-badge[Neutral]"
    return ":red-badge[Negative]"


model, vectorizer = load_model_and_vectorizer()
reviews_df, metrics, meta, errors_df = load_dashboard_data()

if reviews_df is None or model is None or vectorizer is None:
    st.error(
        "Model artifacts not found. Run `python main.py --data data\\1429_1.csv` first.",
        title="Missing model artifacts",
        icon=":material/error:",
    )
    st.stop()

# Sidebar — concise controls & model summary card
with st.sidebar:
    st.markdown("### :material/filter_list: Filters")
    categories = sorted(reviews_df["category"].dropna().unique().tolist())
    selected_categories = st.multiselect(
        "Product category",
        categories,
        default=categories,
        placeholder="Choose categories",
    )
    selected_sentiments = st.pills(
        "Sentiment class",
        SENTIMENT_LABELS,
        default=SENTIMENT_LABELS,
        selection_mode="multi",
    )
    if not selected_sentiments:
        selected_sentiments = SENTIMENT_LABELS

    valid_dates = reviews_df["review_date"].dropna()
    date_range = None
    if len(valid_dates) > 0:
        min_date = valid_dates.min().date()
        max_date = valid_dates.max().date()
        date_range = st.date_input("Review date range", value=(min_date, max_date))

    if meta:
        st.space("small")
        with st.container(border=True):
            st.caption("Active model")
            st.markdown(f"**{meta['best_model']}**")
            st.caption(
                f"Train: `{meta['train_size']:,}` · Test: `{meta['test_size']:,}`  \n"
                f"TF-IDF vocab: `{meta['vocab_size']:,}` n-grams"
            )

filtered = reviews_df[
    reviews_df["category"].isin(selected_categories)
    & reviews_df["sentiment"].isin(selected_sentiments)
].copy()

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_d, end_d = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
    filtered = filtered[
        (filtered["review_date"] >= start_d) & (filtered["review_date"] <= end_d)
    ]

# Header
st.title("Sentiment lens", icon=":material/analytics:")
st.caption(
    "E-commerce review intelligence · negation-aware NLP, TF-IDF bigrams, class-imbalance-aware model selection, and linear feature attribution."
)

# KPI row — equal-height bordered cards with deltas showing dataset insight
total_all = len(reviews_df)
total = len(filtered)
pos_count = int((filtered["sentiment"] == "positive").sum())
neu_count = int((filtered["sentiment"] == "neutral").sum())
neg_count = int((filtered["sentiment"] == "negative").sum())
avg_rating = float(filtered["rating"].mean()) if total else 0.0

macro_f1 = metrics["f1_macro"] if metrics else 0.0
nb_f1 = (
    metrics["comparison"].get("Multinomial Naive Bayes", {}).get("test_f1_macro", 0.0)
    if metrics
    else 0.0
)
f1_gain = macro_f1 - nb_f1

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    with st.container(border=True, height="stretch"):
        st.metric(
            "Reviews in view",
            f"{total:,}",
            delta=f"{total / total_all * 100:.0f}% of dataset" if total_all else None,
            delta_color="off",
        )
with k2:
    with st.container(border=True, height="stretch"):
        st.metric(
            "Positive share",
            f"{pos_count / total * 100:.1f}%" if total else "0.0%",
            delta=f"{avg_rating:.2f} avg stars",
            delta_color="off",
        )
with k3:
    with st.container(border=True, height="stretch"):
        st.metric(
            "Neutral share",
            f"{neu_count / total * 100:.1f}%" if total else "0.0%",
            delta=f"{neu_count:,} reviews",
            delta_color="off",
        )
with k4:
    with st.container(border=True, height="stretch"):
        st.metric(
            "Negative share",
            f"{neg_count / total * 100:.1f}%" if total else "0.0%",
            delta=f"{neg_count:,} reviews",
            delta_color="off",
        )
with k5:
    with st.container(border=True, height="stretch"):
        st.metric(
            "Best macro F1",
            f"{macro_f1:.3f}",
            delta=f"{f1_gain:+.3f} vs Naive Bayes",
            help="Optimized for Macro F1 instead of raw accuracy to avoid ignoring minority negative and neutral reviews.",
        )

st.space("small")

tab_overview, tab_predict, tab_models, tab_errors = st.tabs(
    [
        ":material/monitoring: Overview & trends",
        ":material/psychology: Live inference & explainability",
        ":material/compare: Benchmarks & features",
        ":material/troubleshoot: Error analysis",
    ]
)

# ---------------------------------------------------------------------------
# TAB 1: Overview & trends
# ---------------------------------------------------------------------------
with tab_overview:
    if total == 0:
        st.warning("No reviews match the current sidebar filters.", icon=":material/filter_alt_off:")
    else:
        pos_ratio = pos_count / total * 100
        if pos_ratio >= 75:
            st.info(
                f"Positive reviews make up **{pos_ratio:.1f}%** of the active slice. "
                "Because customer ratings are heavily skewed, we train with `class_weight='balanced'` "
                "and select the winning model by **Macro F1** rather than accuracy.",
                title="Class imbalance detected",
                icon=":material/balance:",
            )

        c_left, c_right = st.columns([1, 1.45])
        with c_left:
            with st.container(border=True, height="stretch"):
                st.subheader("Sentiment composition", icon=":material/donut_large:")
                dist_df = pd.DataFrame(
                    {
                        "sentiment": ["Positive", "Neutral", "Negative"],
                        "count": [pos_count, neu_count, neg_count],
                    }
                )
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "item", "formatter": "{b}: {c} ({d}%)"},
                        "legend": {"bottom": 0},
                        "color": [
                            SENTIMENT_COLORS["positive"],
                            SENTIMENT_COLORS["neutral"],
                            SENTIMENT_COLORS["negative"],
                        ],
                        "dataset": {"source": dist_df},
                        "series": [
                            {
                                "type": "pie",
                                "radius": ["48%", "74%"],
                                "center": ["50%", "44%"],
                                "label": {"formatter": "{d}%"},
                                "encode": {"itemName": "sentiment", "value": "count"},
                            }
                        ],
                    },
                    height=310,
                    alt=f"Sentiment composition: {pos_ratio:.1f}% positive, {neu_count / total * 100:.1f}% neutral, {neg_count / total * 100:.1f}% negative",
                )

        with c_right:
            with st.container(border=True, height="stretch"):
                st.subheader("Top categories by review volume", icon=":material/category:")
                top_cats = filtered["category"].value_counts().head(8).index.tolist()
                cat_piv = (
                    filtered[filtered["category"].isin(top_cats)]
                    .pivot_table(
                        index="category",
                        columns="sentiment",
                        values="rating",
                        aggfunc="count",
                        fill_value=0,
                    )
                    .reindex(columns=SENTIMENT_LABELS, fill_value=0)
                )
                cat_piv["total"] = cat_piv.sum(axis=1)
                cat_piv = cat_piv.sort_values("total", ascending=True).drop(columns=["total"]).reset_index()
                cat_piv = cat_piv.rename(
                    columns={"negative": "Negative", "neutral": "Neutral", "positive": "Positive"}
                )
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                        "legend": {"bottom": 0},
                        "grid": {"left": "3%", "right": "4%", "top": 12, "bottom": 42, "containLabel": True},
                        "color": [
                            SENTIMENT_COLORS["negative"],
                            SENTIMENT_COLORS["neutral"],
                            SENTIMENT_COLORS["positive"],
                        ],
                        "dataset": {"source": cat_piv},
                        "xAxis": {"type": "value"},
                        "yAxis": {"type": "category"},
                        "series": [
                            {"type": "bar", "stack": "s", "name": "Negative", "encode": {"x": "Negative", "y": "category"}},
                            {"type": "bar", "stack": "s", "name": "Neutral", "encode": {"x": "Neutral", "y": "category"}},
                            {"type": "bar", "stack": "s", "name": "Positive", "encode": {"x": "Positive", "y": "category"}},
                        ],
                    },
                    height=310,
                    alt="Stacked review counts across top product categories by sentiment",
                )

        if filtered["review_date"].notna().any():
            with st.container(border=True):
                h_col, toggle_col = st.columns([2, 1], vertical_alignment="center")
                with h_col:
                    st.subheader("Sentiment trend over time", icon=":material/show_chart:")
                with toggle_col:
                    trend_mode = st.segmented_control(
                        "Trend display mode",
                        ["Normalized %", "Review count"],
                        default="Normalized %",
                        label_visibility="collapsed",
                    )

                trend_df = filtered.dropna(subset=["review_date"]).copy()
                trend_df["month"] = trend_df["review_date"].dt.to_period("M").astype(str)
                monthly = (
                    trend_df.pivot_table(
                        index="month",
                        columns="sentiment",
                        values="rating",
                        aggfunc="count",
                        fill_value=0,
                    )
                    .reindex(columns=SENTIMENT_LABELS, fill_value=0)
                    .sort_index()
                )
                if trend_mode == "Normalized %":
                    row_sums = monthly.sum(axis=1).replace(0, np.nan)
                    monthly = (monthly.div(row_sums, axis=0) * 100).round(1).fillna(0)
                    y_axis_cfg = {"type": "value", "max": 100, "axisLabel": {"formatter": "{value}%"}}
                    chart_alt = "Monthly normalized sentiment percentage trend over time"
                else:
                    y_axis_cfg = {"type": "value"}
                    chart_alt = "Monthly review counts over time by sentiment"

                monthly = monthly.reset_index().rename(
                    columns={"negative": "Negative", "neutral": "Neutral", "positive": "Positive"}
                )
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "legend": {"top": 0},
                        "grid": {"left": "3%", "right": "3%", "top": 38, "bottom": 58, "containLabel": True},
                        "color": [
                            SENTIMENT_COLORS["negative"],
                            SENTIMENT_COLORS["neutral"],
                            SENTIMENT_COLORS["positive"],
                        ],
                        "dataZoom": [{"type": "inside"}, {"type": "slider", "height": 18, "bottom": 8}],
                        "dataset": {"source": monthly},
                        "xAxis": {"type": "category"},
                        "yAxis": y_axis_cfg,
                        "series": [
                            {
                                "type": "line",
                                "name": "Negative",
                                "smooth": True,
                                "showSymbol": False,
                                "areaStyle": {"opacity": 0.14},
                                "encode": {"x": "month", "y": "Negative"},
                            },
                            {
                                "type": "line",
                                "name": "Neutral",
                                "smooth": True,
                                "showSymbol": False,
                                "areaStyle": {"opacity": 0.14},
                                "encode": {"x": "month", "y": "Neutral"},
                            },
                            {
                                "type": "line",
                                "name": "Positive",
                                "smooth": True,
                                "showSymbol": False,
                                "areaStyle": {"opacity": 0.14},
                                "encode": {"x": "month", "y": "Positive"},
                            },
                        ],
                    },
                    height=330,
                    alt=chart_alt,
                )

# ---------------------------------------------------------------------------
# TAB 2: Live inference & explainability
# ---------------------------------------------------------------------------
with tab_predict:
    st.subheader("Test any review with token-level attribution", icon=":material/psychology:")
    st.caption(
        "Pick an edge-case preset or type your own review to inspect preprocessing, class probabilities, "
        "and exact TF-IDF × coefficient contributions."
    )

    if "review_draft" not in st.session_state:
        st.session_state["review_draft"] = PRESET_REVIEWS["Negation test"]

    preset_choice = st.pills(
        "Try an edge-case preset",
        list(PRESET_REVIEWS.keys()),
        selection_mode="single",
        key="preset_pill",
    )
    if preset_choice:
        st.session_state["review_draft"] = PRESET_REVIEWS[preset_choice]

    review_input = st.text_area(
        "Customer review text",
        value=st.session_state["review_draft"],
        height=110,
        placeholder="Paste a product review here...",
    )
    analyze_clicked = st.button("Analyze sentiment", type="primary", icon=":material/bolt:")

    if analyze_clicked or review_input.strip():
        cleaned = preprocess_text(review_input)
        if not cleaned:
            st.warning("Enter a review containing meaningful text.", icon=":material/warning:")
        else:
            tfidf_row = vectorizer.transform([cleaned])
            prediction = model.predict(tfidf_row)[0]
            probabilities = model.predict_proba(tfidf_row)[0]
            classes = list(model.classes_)
            top_conf = float(max(probabilities))
            active_vocab = int(tfidf_row.nnz)

            r1, r2 = st.columns([1, 1.2])
            with r1:
                with st.container(border=True, height="stretch"):
                    st.caption("Prediction summary")
                    st.markdown(f"## {_sentiment_badge(prediction)}")
                    st.metric("Confidence", f"{top_conf * 100:.1f}%")
                    st.caption(f"Matched TF-IDF vocabulary terms: **{active_vocab}**")
                    with st.expander("Inspect preprocessed tokens", icon=":material/code:"):
                        st.code(cleaned, language=None)

                    prob_df = pd.DataFrame(
                        {
                            "Sentiment": [c.capitalize() for c in classes],
                            "Probability": [round(float(p), 4) for p in probabilities],
                        }
                    )
                    st.echarts_chart(
                        {
                            "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                            "grid": {"left": "3%", "right": "8%", "top": 12, "bottom": 12, "containLabel": True},
                            "dataset": {"source": prob_df},
                            "xAxis": {"type": "value", "max": 1, "axisLabel": {"formatter": "percent"}},
                            "yAxis": {"type": "category"},
                            "series": [
                                {
                                    "type": "bar",
                                    "encode": {"x": "Probability", "y": "Sentiment"},
                                    "label": {"show": True, "position": "right", "formatter": "percent"},
                                }
                            ],
                        },
                        height=170,
                        alt=f"Predicted class probabilities, highest for {prediction} at {top_conf * 100:.1f}%",
                    )

            with r2:
                with st.container(border=True, height="stretch"):
                    st.subheader(
                        f"Why `{prediction}`? Token contributions",
                        icon=":material/insights:",
                    )
                    st.caption(
                        "Computed as `TF-IDF weight × model coefficient` for the predicted class. "
                        "Positive bars push toward the prediction; negative bars oppose it."
                    )
                    contrib_df = explain_prediction_tokens(model, vectorizer, tfidf_row, prediction, top_k=10)
                    if len(contrib_df) == 0:
                        st.info("No matched vocabulary features available for attribution.")
                    else:
                        contrib_items = [
                            {
                                "value": float(row.contribution),
                                "itemStyle": {
                                    "color": SENTIMENT_COLORS["positive"]
                                    if row.contribution >= 0
                                    else SENTIMENT_COLORS["negative"]
                                },
                            }
                            for row in contrib_df.itertuples()
                        ]
                        st.echarts_chart(
                            {
                                "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                                "grid": {"left": "3%", "right": "6%", "top": 12, "bottom": 18, "containLabel": True},
                                "xAxis": {"type": "value"},
                                "yAxis": {"type": "category", "data": contrib_df["feature"].tolist()},
                                "series": [
                                    {
                                        "type": "bar",
                                        "name": "Contribution",
                                        "data": contrib_items,
                                    }
                                ],
                            },
                            height=290,
                            alt=f"Top word and bigram contributions driving the {prediction} prediction",
                        )

# ---------------------------------------------------------------------------
# TAB 3: Benchmarks & learned features
# ---------------------------------------------------------------------------
with tab_models:
    if not metrics:
        st.info("No evaluation metrics found yet. Run `python main.py` to generate them.")
    else:
        st.subheader("Why Macro F1 beat raw accuracy", icon=":material/compare:")
        comp_df = (
            pd.DataFrame(metrics["comparison"])
            .T.reset_index()
            .rename(
                columns={
                    "index": "Model",
                    "cv_f1_macro_mean": "CV Macro F1",
                    "cv_f1_macro_std": "CV Std",
                    "test_accuracy": "Test Accuracy",
                    "test_f1_macro": "Test Macro F1",
                    "test_f1_weighted": "Test Weighted F1",
                }
            )
        )

        m_left, m_right = st.columns([1.35, 1])
        with m_left:
            with st.container(border=True, height="stretch"):
                st.caption("Model benchmark comparison (held-out test set)")
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                        "legend": {"bottom": 0},
                        "grid": {"left": "3%", "right": "4%", "top": 16, "bottom": 42, "containLabel": True},
                        "dataset": {"source": comp_df},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "min": 0, "max": 1},
                        "series": [
                            {"type": "bar", "name": "Test Accuracy", "encode": {"x": "Model", "y": "Test Accuracy"}},
                            {"type": "bar", "name": "Test Macro F1", "encode": {"x": "Model", "y": "Test Macro F1"}},
                            {"type": "bar", "name": "Test Weighted F1", "encode": {"x": "Model", "y": "Test Weighted F1"}},
                        ],
                    },
                    height=300,
                    alt="Comparison of accuracy, macro F1, and weighted F1 across three classifiers",
                )

        with m_right:
            with st.container(border=True, height="stretch"):
                st.caption("Per-class evaluation metrics")
                if metrics.get("classification_report"):
                    rep = metrics["classification_report"]
                    class_rows = [
                        {
                            "Class": c.capitalize(),
                            "Precision": round(rep[c]["precision"], 3),
                            "Recall": round(rep[c]["recall"], 3),
                            "F1-score": round(rep[c]["f1-score"], 3),
                            "Support": int(rep[c]["support"]),
                        }
                        for c in SENTIMENT_LABELS
                        if c in rep
                    ]
                    st.dataframe(
                        pd.DataFrame(class_rows),
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "Precision": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                            "Recall": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                            "F1-score": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                            "Support": st.column_config.NumberColumn(format="%d"),
                        },
                        alt="Per-class precision, recall, F1-score, and support on the test set",
                    )
                    st.caption(
                        f"Total test samples: **{metrics['num_test_samples']:,}** · "
                        f"Misclassified: **{metrics['num_misclassified']:,}** "
                        f"({metrics['num_misclassified'] / metrics['num_test_samples'] * 100:.1f}%)"
                    )

        st.dataframe(
            comp_df,
            width="stretch",
            hide_index=True,
            column_config={
                "CV Macro F1": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f"),
                "Test Accuracy": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f"),
                "Test Macro F1": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f"),
                "Test Weighted F1": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f"),
            },
            alt="Full cross-validation and test metrics table for all three trained models",
        )

        st.space("small")
        with st.container(border=True):
            fh_col, fp_col = st.columns([1.4, 1], vertical_alignment="center")
            with fh_col:
                st.subheader("Top learned n-grams per class", icon=":material/tag:")
            with fp_col:
                inspect_class = st.segmented_control(
                    "Inspect sentiment class",
                    SENTIMENT_LABELS,
                    default="negative",
                    label_visibility="collapsed",
                )
            top_feats = get_top_class_features(model, vectorizer, inspect_class, top_n=12)
            if len(top_feats) > 0:
                top_feats_plot = top_feats.sort_values("weight", ascending=True)
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                        "grid": {"left": "3%", "right": "6%", "top": 12, "bottom": 18, "containLabel": True},
                        "color": [SENTIMENT_COLORS[inspect_class]],
                        "dataset": {"source": top_feats_plot},
                        "xAxis": {"type": "value"},
                        "yAxis": {"type": "category"},
                        "series": [
                            {
                                "type": "bar",
                                "name": "Weight",
                                "encode": {"x": "weight", "y": "feature"},
                            }
                        ],
                    },
                    height=320,
                    alt=f"Top 12 TF-IDF features with highest learned weights for {inspect_class} sentiment",
                )
            else:
                st.caption("Feature weights are not exposed by the active model.")

# ---------------------------------------------------------------------------
# TAB 4: Error analysis workbench
# ---------------------------------------------------------------------------
with tab_errors:
    st.subheader("Misclassified reviews workbench", icon=":material/troubleshoot:")
    if errors_df is None or len(errors_df) == 0:
        st.success(
            "Zero misclassified reviews on the current test split.",
            icon=":material/check_circle:",
        )
    else:
        st.caption(
            "Sorting by **highest confidence** first exposes the most dangerous mistakes — "
            "typically sarcasm, rating-vs-text mismatches, or mixed sentiment reviews."
        )
        e1, e2, e3 = st.columns([1, 1, 1.2])
        with e1:
            true_filter = st.multiselect(
                "True sentiment",
                SENTIMENT_LABELS,
                default=SENTIMENT_LABELS,
                key="err_true",
            )
        with e2:
            pred_filter = st.multiselect(
                "Predicted sentiment",
                SENTIMENT_LABELS,
                default=SENTIMENT_LABELS,
                key="err_pred",
            )
        with e3:
            min_conf = st.slider(
                "Minimum model confidence",
                min_value=0.0,
                max_value=1.0,
                value=0.5,
                step=0.05,
            )

        filtered_errors = errors_df[
            errors_df["true_sentiment"].isin(true_filter)
            & errors_df["predicted_sentiment"].isin(pred_filter)
            & (errors_df["confidence"].fillna(0) >= min_conf)
        ].copy()

        pair_df = (
            filtered_errors.assign(
                pair=filtered_errors["true_sentiment"] + " → " + filtered_errors["predicted_sentiment"]
            )["pair"]
            .value_counts()
            .reset_index()
        )
        pair_df.columns = ["confusion_pair", "count"]

        ec1, ec2 = st.columns([1, 1.4])
        with ec1:
            with st.container(border=True, height="stretch"):
                st.caption(f"Confusion pairs ({len(filtered_errors):,} errors shown)")
                if len(pair_df) > 0:
                    st.echarts_chart(
                        {
                            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                            "grid": {"left": "3%", "right": "8%", "top": 12, "bottom": 12, "containLabel": True},
                            "dataset": {"source": pair_df.sort_values("count", ascending=True)},
                            "xAxis": {"type": "value"},
                            "yAxis": {"type": "category"},
                            "series": [{"type": "bar", "encode": {"x": "count", "y": "confusion_pair"}}],
                        },
                        height=250,
                        alt="Frequency of true-to-predicted sentiment confusion pairs",
                    )
        with ec2:
            with st.container(border=True, height="stretch"):
                st.caption("Common error patterns on Amazon reviews")
                st.markdown(
                    "- **Rating–text mismatch:** Customers give 3 stars while writing glowing praise (or vice versa).\n"
                    "- **Mixed sentiment:** Positive intro paired with a defect complaint confuses bag-of-words models.\n"
                    "- **Sarcasm / irony:** Words like *'great'* or *'premium'* used negatively flip linear weights.\n"
                    "- **Class imbalance trade-off:** `class_weight='balanced'` improves negative/neutral recall at the cost of some positive false alarms."
                )
                st.download_button(
                    "Download filtered errors CSV",
                    data=filtered_errors.to_csv(index=False).encode("utf-8"),
                    file_name="filtered_misclassified_reviews.csv",
                    mime="text/csv",
                    icon=":material/download:",
                )

        st.dataframe(
            filtered_errors,
            width="stretch",
            hide_index=True,
            column_config={
                "confidence": st.column_config.ProgressColumn(
                    "Confidence", min_value=0, max_value=1, format="%.2f"
                ),
                "rating": st.column_config.NumberColumn("Stars", format="%d ★"),
            },
            alt="Filterable table of misclassified customer reviews sorted by confidence",
        )
