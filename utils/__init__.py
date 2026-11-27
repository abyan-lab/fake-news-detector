"""Backend utility package for Fake News Detection & Website Credibility Analysis."""

from utils.text_cleaner import clean_text
from utils.scraper import is_url, extract_article
from utils.credibility import analyze_credibility
from utils.explainer import generate_explanation

__all__ = [
    "clean_text",
    "is_url",
    "extract_article",
    "analyze_credibility",
    "generate_explanation",
]
