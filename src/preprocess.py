"""Text preprocessing pipeline: cleaning, tokenization, stopword removal, lemmatization."""

import re

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Keep negation & contrast words that strongly affect sentiment polarity
KEEP_WORDS = {
    "no", "not", "nor", "never", "neither", "nobody", "none", "nothing",
    "nowhere", "but", "however", "yet", "though", "although", "hardly",
    "barely", "scarcely", "very", "too", "only", "against", "without",
}

CONTRACTIONS = {
    "won't": "will not",
    "can't": "can not",
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "haven't": "have not",
    "hasn't": "has not",
    "hadn't": "had not",
    "wouldn't": "would not",
    "shouldn't": "should not",
    "couldn't": "could not",
    "it's": "it is",
    "i'm": "i am",
    "that's": "that is",
    "there's": "there is",
}

FALLBACK_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "for", "from",
    "has", "have", "he", "in", "is", "it", "its", "of", "on", "that", "the",
    "to", "was", "were", "will", "with", "this", "these", "those", "i", "my",
    "me", "we", "our", "you", "your", "they", "their", "them", "or", "so",
}

_HTML_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_WHITESPACE_RE = re.compile(r"\s+")


def _ensure_nltk_data() -> bool:
    """Ensure required NLTK corpora are available; return False if unavailable."""
    required = [
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
    ]
    available = True
    for resource_path, package_name in required:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            try:
                nltk.download(package_name, quiet=True)
            except Exception:
                available = False
    return available


_NLTK_READY = _ensure_nltk_data()
if _NLTK_READY:
    try:
        _STOP_WORDS = set(stopwords.words("english")) - KEEP_WORDS
        _LEMMATIZER = WordNetLemmatizer()
    except LookupError:
        _NLTK_READY = False
        _STOP_WORDS = FALLBACK_STOPWORDS - KEEP_WORDS
        _LEMMATIZER = None
else:
    _STOP_WORDS = FALLBACK_STOPWORDS - KEEP_WORDS
    _LEMMATIZER = None


def expand_contractions(text: str) -> str:
    """Expand common English contractions while preserving negation."""
    for contraction, expansion in CONTRACTIONS.items():
        text = re.sub(rf"\b{re.escape(contraction)}\b", expansion, text)
    return text


def clean_text(text: str) -> str:
    """Lowercase, strip HTML/URLs, expand contractions, and remove punctuation."""
    if not isinstance(text, str):
        return ""
    text = text.lower().replace("\u2019", "'")
    text = _HTML_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = expand_contractions(text)
    text = _NON_ALPHA_RE.sub(" ", text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def preprocess_text(text: str) -> str:
    """Run full NLP preprocessing: clean -> tokenize -> stopword filter -> lemmatize."""
    cleaned = clean_text(text)
    if not cleaned:
        return ""

    if _NLTK_READY and _LEMMATIZER is not None:
        tokens = word_tokenize(cleaned)
        processed = [
            _LEMMATIZER.lemmatize(tok)
            for tok in tokens
            if tok not in _STOP_WORDS and len(tok) > 1
        ]
    else:
        tokens = cleaned.split()
        processed = [
            tok for tok in tokens if tok not in _STOP_WORDS and len(tok) > 1
        ]

    return " ".join(processed)


def preprocess_dataframe(df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    """Add a `clean_text` column to a reviews DataFrame and drop empty results."""
    result = df.copy()
    result["clean_text"] = result[text_col].astype(str).apply(preprocess_text)
    result = result[result["clean_text"].str.strip().ne("")]
    return result.reset_index(drop=True)
