"""Text cleaning and normalization utilities for NLP pipeline."""

import re
from typing import Set

# Fallback set of standard English stopwords (NLTK-compatible)
FALLBACK_STOPWORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can't", "cannot", "could", "couldn't",
    "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down", "during",
    "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't",
    "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here",
    "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i",
    "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's",
    "its", "itself", "let's", "me", "more", "most", "mustn't", "my", "myself",
    "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought",
    "our", "ours", "ourselves", "out", "over", "own", "same", "shan't", "she",
    "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such",
    "than", "that", "that's", "the", "their", "theirs", "them", "themselves",
    "then", "there", "there's", "these", "they", "they'd", "they'll", "they're",
    "they've", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've", "were",
    "weren't", "what", "what's", "when", "when's", "where", "where's", "which",
    "while", "who", "who's", "whom", "why", "why's", "with", "won't", "would",
    "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours",
    "yourself", "yourselves"
}

_STOPWORDS: Set[str] = set()

def _load_stopwords() -> Set[str]:
    """Load stopwords from NLTK if locally available, otherwise immediately return fallback stopwords."""
    global _STOPWORDS
    if _STOPWORDS:
        return _STOPWORDS

    try:
        from nltk.corpus import stopwords
        _STOPWORDS = set(stopwords.words("english"))
    except Exception:
        _STOPWORDS = set(FALLBACK_STOPWORDS)

    return _STOPWORDS


def clean_text(text: str) -> str:
    """
    Cleans raw text for machine learning inference and training.
    
    Processing steps:
      1. Converts text to lowercase
      2. Removes URLs (http/https/www)
      3. Strips HTML tags
      4. Removes punctuation and special characters via regex
      5. Normalizes extra whitespace
      6. Filters out English stopwords (with fallback)
    
    Args:
        text: Raw text string.
        
    Returns:
        Cleaned, normalized text string.
    """
    if not text or not isinstance(text, str):
        return ""

    # 1. Lowercase
    cleaned = text.lower()

    # 2. Remove URLs
    cleaned = re.sub(r"https?://\S+|www\.\S+", " ", cleaned)

    # 3. Strip HTML tags
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)

    # 4. Remove punctuation & special characters (keep only letters and spaces)
    cleaned = re.sub(r"[^a-zA-Z\s]", " ", cleaned)

    # 5. Normalize whitespace
    tokens = cleaned.split()

    # 6. Remove English stopwords
    stopwords_set = _load_stopwords()
    filtered_tokens = [tok for tok in tokens if tok not in stopwords_set and len(tok) > 1]

    return " ".join(filtered_tokens)
