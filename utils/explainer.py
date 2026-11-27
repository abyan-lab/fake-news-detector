"""Explainability engine for model predictions and linguistic heuristics."""

import re
from typing import Any, Dict, List, Optional
import numpy as np


SENSATIONAL_BUZZWORDS = [
    r"\bBREAKING\b",
    r"\bSHOCKING\b",
    r"\bEXPOSED\b",
    r"\bSECRET\b",
    r"\bTHEY DON'?T WANT YOU TO KNOW\b",
    r"\bBOMBSHELL\b",
    r"\bCONSPIRACY\b",
    r"\bURGENT\b",
    r"\bWARNING\b",
    r"\bDEEP STATE\b",
    r"\bCOVER-?UP\b",
    r"\bUNBELIEVABLE\b",
    r"\bWAKE UP\b",
    r"\bMAINSTREAM MEDIA WON'?T TELL YOU\b",
    r"\bMIRACLE CURE\b",
]


def _check_linguistic_heuristics(
    raw_text: str,
    cleaned_text: str,
    meta: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Run rule-based linguistic and metadata checks on the text."""
    explanations: List[str] = []

    # 1. Punctuation sensationalism (e.g., !!! or ??? or !?!?)
    excessive_punct = re.findall(r"([!?]{2,})", raw_text)
    if excessive_punct:
        sample_punct = ", ".join(f"'{p}'" for p in sorted(list(set(excessive_punct)))[:3])
        explanations.append(
            f"Sensational punctuation detected: Repeated exclamation or question marks ({sample_punct}) were found, typical of emotive clickbait."
        )

    # 2. Sensationalist ALL-CAPS Buzzwords
    matched_buzzwords = []
    for pattern in SENSATIONAL_BUZZWORDS:
        matches = re.findall(pattern, raw_text, re.IGNORECASE)
        if matches:
            matched_buzzwords.extend([m.upper() for m in matches])

    if matched_buzzwords:
        unique_buzzwords = list(dict.fromkeys(matched_buzzwords))[:4]
        buzzword_str = ", ".join(f"'{w}'" for w in unique_buzzwords)
        explanations.append(
            f"Sensationalist buzzwords detected: Contains high-arousal rhetoric ({buzzword_str}) designed to provoke emotional reactions."
        )

    # 3. Capitalization distribution
    all_caps_words = re.findall(r"\b[A-Z]{4,}\b", raw_text)
    # Exclude common corporate/state abbreviations
    filtered_caps = [
        w for w in all_caps_words
        if w not in {"NASA", "NATO", "COVID", "USAF", "FEMA", "UNICEF", "HTML", "HTTP", "HTTPS", "OECD", "OPEC", "ESPN"}
    ]
    if len(filtered_caps) >= 5:
        explanations.append(
            f"Excessive capitalized words: Found {len(filtered_caps)} uppercase words, signaling aggressive headline exaggeration."
        )

    # 4. Text length adequacy
    words = cleaned_text.split()
    if len(words) < 40:
        explanations.append(
            f"Unusually brief article ({len(words)} words): Short texts frequently lack substantive evidence, context, or investigative depth."
        )
    elif len(words) >= 150:
        explanations.append(
            f"Substantial article length ({len(words)} words): Narrative provides journalistic structure and investigative depth."
        )

    # 5. Metadata attribution (if URL metadata was supplied)
    if meta is not None:
        authors = meta.get("authors") or []
        if not authors:
            explanations.append(
                "Missing author byline: No verifiable author attribution was provided in the article metadata."
            )
        else:
            author_names = ", ".join(authors[:2])
            explanations.append(
                f"Documented author attribution: Published with byline attributed to {author_names}."
            )

        pub_date = meta.get("publish_date")
        if pub_date:
            explanations.append(f"Recorded timestamp: Article carries explicit publication date ({pub_date}).")

    return explanations


def _extract_influential_terms(
    cleaned_text: str,
    vectorizer,
    model,
    prediction: int,
    top_k: int = 5,
) -> List[str]:
    """Identify the most influential n-grams from the input text pushing toward the prediction."""
    if vectorizer is None or model is None or not hasattr(model, "feature_log_prob_"):
        return []

    try:
        feature_names = vectorizer.get_feature_names_out()
        tfidf_vec = vectorizer.transform([cleaned_text])

        # Get non-zero indices for this text
        indices = tfidf_vec.indices
        if len(indices) == 0:
            return []

        weights = tfidf_vec.data
        class_idx = prediction  # 0 = Fake, 1 = Real
        opp_class_idx = 1 - class_idx

        # Log likelihood ratio of class vs opposite class, weighted by tf-idf
        log_prob_diff = model.feature_log_prob_[class_idx, indices] - model.feature_log_prob_[opp_class_idx, indices]
        salience = log_prob_diff * weights

        # Top features favoring the predicted class
        top_order = np.argsort(salience)[::-1]
        influential_terms = []
        for idx in top_order:
            if salience[idx] > 0 and len(influential_terms) < top_k:
                influential_terms.append(feature_names[indices[idx]])

        return influential_terms
    except Exception:
        return []


def generate_explanation(
    raw_text: str,
    cleaned_text: str,
    vectorizer: Any,
    model: Any,
    prediction: int,
    meta: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """
    Combines rule-based linguistic heuristics with Naive Bayes TF-IDF feature
    importance to explain why an article was classified as Real or Fake.
    
    Args:
        raw_text: Original raw input text before cleaning.
        cleaned_text: Preprocessed text used for inference.
        vectorizer: Trained scikit-learn TfidfVectorizer.
        model: Trained scikit-learn MultinomialNB.
        prediction: Predicted class (0 = Fake, 1 = Real).
        meta: Optional article metadata (authors, publish_date, etc.).
        
    Returns:
        List of human-readable explanation bullet points.
    """
    bullets: List[str] = []

    # Overall verdict description
    verdict_label = "Real / Credible" if prediction == 1 else "Fake / Sensationalist"
    bullets.append(f"Model Verdict: Classified as {verdict_label} based on trained lexical patterns.")

    # 1. Feature Log-Probability Influence
    influential_terms = _extract_influential_terms(cleaned_text, vectorizer, model, prediction)
    if influential_terms:
        terms_formatted = ", ".join(f"'{term}'" for term in influential_terms)
        if prediction == 1:
            bullets.append(
                f"Lexical credibility indicators: The vocabulary features [{terms_formatted}] strongly align with verified journalistic reporting in the training corpus."
            )
        else:
            bullets.append(
                f"Lexical misinformation indicators: The vocabulary features [{terms_formatted}] strongly correlate with sensationalist and unverified content in the training corpus."
            )

    # 2. Rule-Based Linguistic & Metadata Explanations
    heuristic_bullets = _check_linguistic_heuristics(raw_text, cleaned_text, meta)
    bullets.extend(heuristic_bullets)

    return bullets
