"""Data loading utilities for Amazon Product Reviews datasets."""

from datetime import datetime, timedelta
from pathlib import Path
import random

import pandas as pd

from src.config import SAMPLE_DATA_PATH, ensure_directories

# Common column schemas found in Kaggle Amazon Product Reviews datasets
TEXT_COL_CANDIDATES = ["text", "Text", "reviewText", "reviews.text", "review", "content", "Summary"]
RATING_COL_CANDIDATES = ["rating", "Score", "overall", "reviews.rating", "stars", "score"]
DATE_COL_CANDIDATES = ["review_date", "date", "Time", "reviewTime", "reviews.date"]
CATEGORY_COL_CANDIDATES = ["category", "product_category", "categories", "ProductId"]
PRODUCT_COL_CANDIDATES = ["product_name", "name", "title", "asin", "ProductId"]


def rating_to_sentiment(rating: float) -> str:
    """Map a 1-5 star rating to a 3-class sentiment label."""
    if rating <= 2:
        return "negative"
    if rating == 3:
        return "neutral"
    return "positive"


def _find_first_column(columns: pd.Index, candidates: list[str]) -> str | None:
    """Return the first matching column name from a list of candidates."""
    for col in candidates:
        if col in columns:
            return col
    return None


def load_reviews_csv(path: str | Path) -> pd.DataFrame:
    """Load a product reviews CSV and standardize its schema.

    Standard output columns:
        text, rating, sentiment, review_date, category, product_name
    """
    df = pd.read_csv(path, low_memory=False)
    text_col = _find_first_column(df.columns, TEXT_COL_CANDIDATES)
    rating_col = _find_first_column(df.columns, RATING_COL_CANDIDATES)

    if text_col is None or rating_col is None:
        raise ValueError(
            f"Could not detect text/rating columns in {path}. "
            f"Available columns: {list(df.columns)}"
        )

    standardized = pd.DataFrame()
    standardized["text"] = df[text_col].astype(str)
    standardized["rating"] = pd.to_numeric(df[rating_col], errors="coerce")

    date_col = _find_first_column(df.columns, DATE_COL_CANDIDATES)
    if date_col is not None:
        parsed = pd.to_datetime(df[date_col], errors="coerce", utc=True)
        if parsed.notna().sum() == 0 and pd.api.types.is_numeric_dtype(df[date_col]):
            parsed = pd.to_datetime(df[date_col], unit="s", errors="coerce", utc=True)
        standardized["review_date"] = parsed.dt.tz_localize(None)
    else:
        standardized["review_date"] = pd.NaT

    category_col = _find_first_column(df.columns, CATEGORY_COL_CANDIDATES)
    if category_col:
        standardized["category"] = (
            df[category_col].astype(str).str.split(",").str[0].str.strip()
        )
    else:
        standardized["category"] = "General"

    product_col = _find_first_column(df.columns, PRODUCT_COL_CANDIDATES)
    standardized["product_name"] = df[product_col].astype(str) if product_col else "Unknown Product"

    # Drop invalid rows
    standardized = standardized.dropna(subset=["text", "rating"])
    standardized = standardized[standardized["text"].str.strip().ne("")]
    standardized["rating"] = standardized["rating"].clip(1, 5).round().astype(int)
    standardized["sentiment"] = standardized["rating"].apply(rating_to_sentiment)

    return standardized.reset_index(drop=True)


def generate_sample_dataset(
    output_path: str | Path = SAMPLE_DATA_PATH,
    n_samples: int = 1500,
    seed: int = 42,
) -> Path:
    """Generate a realistic Amazon-style product reviews dataset for offline runs.

    Includes clear reviews, mixed-sentiment reviews, and subtle/ambiguous phrasing
    so model evaluation and misclassification analysis remain meaningful.
    """
    ensure_directories()
    rng = random.Random(seed)

    catalog = {
        "Electronics": [
            "Wireless Earbuds Pro",
            "USB-C Fast Charger",
            "Noise Cancelling Headphones",
            "Bluetooth Portable Speaker",
            "Mechanical Keyboard",
        ],
        "Home & Kitchen": [
            "Stainless Steel Kettle",
            "Ceramic Coffee Mug Set",
            "Compact Air Fryer",
            "Memory Foam Pillow",
            "Silicone Baking Mat",
        ],
        "Books": [
            "Python Data Handbook",
            "Mystery Novel Vol 3",
            "Daily Habit Planner",
            "Modern World History",
            "Minimalist Cookbook",
        ],
        "Beauty": [
            "Hydrating Facial Serum",
            "Daily SPF Moisturizer",
            "Botanical Shampoo",
            "Lip Care Balm Set",
            "Gentle Cleansing Gel",
        ],
        "Sports": [
            "Non-Slip Yoga Mat",
            "Insulated Water Bottle",
            "Resistance Bands Pack",
            "Running Waist Belt",
            "Foam Massage Roller",
        ],
    }

    positive_templates = [
        "Absolutely love this {product}! {detail} Worth every penny.",
        "Amazing quality and fast delivery. {detail} Would definitely buy again.",
        "Exceeded my expectations. The {product} works smoothly and feels durable.",
        "Best {product} I have purchased this year. {detail} Five stars!",
        "Very happy with my purchase. {detail} Highly recommend to everyone.",
        "Great value for the price. {detail} Super easy to use right out of the box.",
        "Works perfectly! Not a single issue so far. {detail}",
        "Solid build quality and thoughtful design. {detail} Very impressed.",
        "I bought this {product} as a gift and it was a huge hit. {detail}",
        "Reliable, effective, and looks great. {detail} No complaints at all.",
    ]
    positive_details = [
        "Battery life lasts all week.",
        "Finish looks premium and sturdy.",
        "Packaging was neat and secure.",
        "Customer support was super helpful.",
        "Setup took less than five minutes.",
        "Comfort level is outstanding.",
        "Performs better than pricier brands.",
        "Colors match the photos accurately.",
    ]

    neutral_templates = [
        "The {product} is okay for the price. {detail} Nothing extraordinary.",
        "It works as described, though {issue}. Average experience overall.",
        "Decent {product}, does the basic job. {detail} Probably wouldn't rush to rebuy.",
        "Mixed feelings about this {product}. {detail} However, {issue}.",
        "Not bad, not great. {detail} Just meets basic expectations.",
        "Good enough for occasional use. {issue}, which is a bit annoying.",
        "Acceptable quality for a budget option. {detail} Wish it felt more refined.",
        "Three stars because {detail} Unfortunately, {issue}.",
    ]
    neutral_details = [
        "shipping arrived on time",
        "the size is convenient",
        "it looks nice enough",
        "it performs reasonably well",
        "instructions were easy to follow",
    ]
    neutral_issues = [
        "it feels slightly flimsy",
        "the lid is a bit tight",
        "color looks slightly duller in person",
        "it takes longer than expected to warm up",
        "the manual could be clearer",
    ]

    negative_templates = [
        "Very disappointed with this {product}. {issue} Complete waste of money.",
        "Terrible quality. Broke after just two days of normal use. {issue}",
        "Do not buy this {product}. {issue} Returning it immediately.",
        "Worst purchase I have made recently. {issue} Customer service did not help.",
        "Stopped working almost immediately. {issue} Extremely frustrated.",
        "Not as advertised at all. {issue} Poor craftsmanship.",
        "Arrived damaged and feels very cheap. {issue} Save your money.",
        "I really wanted to like this {product}, but {issue} Cannot recommend.",
        "Awful experience from start to finish. {issue} Never buying from this brand again.",
    ]
    negative_issues = [
        "It stopped turning on after one charge.",
        "The material cracked right out of the package.",
        "Missing parts inside the box.",
        "Terrible smell and very flimsy finish.",
        "Does not perform even the basic function properly.",
        "Way smaller than shown in the product listing.",
        "Makes a loud rattling noise during use.",
        "Refund process has been slow and unhelpful.",
    ]

    # Subtle / ambiguous reviews that realistically challenge bag-of-words models
    hard_examples = [
        (5, "Thought it would be terrible based on reviews, but I was completely wrong — it's fantastic!"),
        (4, "Not bad at all! Definitely had a few doubts, yet this turned out to be a great buy."),
        (1, "Yeah right, 'premium quality' — lasted exactly one afternoon before dying."),
        (2, "Looks great on the shelf, too bad it barely works when you actually need it."),
        (3, "Love the design, hate the durability. Completely torn on whether to keep it."),
        (3, "Great customer service replaced my defective unit, still just an average product."),
        (4, "Small scratch on delivery, not a big deal since it works wonderfully otherwise."),
        (2, "I don't hate it, I just expected much better quality for this price."),
    ]

    start_date = datetime(2025, 1, 1)
    categories = list(catalog.keys())
    rows = []

    for i in range(n_samples):
        category = rng.choice(categories)
        product = rng.choice(catalog[category])
        # Slight upward trend in later months + realistic review distribution
        days_offset = rng.randint(0, 364)
        review_date = (start_date + timedelta(days=days_offset)).strftime("%Y-%m-%d")

        # 6% hard/ambiguous reviews for realistic error analysis
        if rng.random() < 0.06:
            rating, text = rng.choice(hard_examples)
        else:
            p = rng.random()
            # Realistic e-commerce skew with enough neutral/negative examples to learn well
            if p < 0.25:
                rating = rng.choice([1, 2])
                text = rng.choice(negative_templates).format(
                    product=product.lower(),
                    issue=rng.choice(negative_issues),
                )
            elif p < 0.47:
                rating = 3
                text = rng.choice(neutral_templates).format(
                    product=product.lower(),
                    detail=rng.choice(neutral_details),
                    issue=rng.choice(neutral_issues),
                )
            else:
                rating = rng.choice([4, 5])
                text = rng.choice(positive_templates).format(
                    product=product.lower(),
                    detail=rng.choice(positive_details),
                )

        rows.append(
            {
                "review_id": f"REV-{i + 1:05d}",
                "product_name": product,
                "category": category,
                "review_date": review_date,
                "rating": rating,
                "text": text,
            }
        )

    out_path = Path(output_path)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    return out_path
