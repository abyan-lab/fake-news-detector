"""Unit and integration tests for Fake News Detector backend modules."""

from pathlib import Path
import joblib
import pytest
from utils.text_cleaner import clean_text
from utils.scraper import is_url, extract_article
from utils.credibility import analyze_credibility
from utils.explainer import generate_explanation

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


class TestTextCleaner:
    def test_clean_text_basic(self):
        sample = "BREAKING NEWS: Visit https://news.example.com or <b>click here</b> for the shocking update!!!"
        cleaned = clean_text(sample)
        assert "http" not in cleaned
        assert "www" not in cleaned
        assert "<" not in cleaned
        assert ">" not in cleaned
        assert "!" not in cleaned
        assert cleaned == cleaned.lower()

    def test_clean_text_removes_stopwords(self):
        sample = "This is a comprehensive report by the international committee"
        cleaned = clean_text(sample)
        tokens = cleaned.split()
        assert "comprehensive" in tokens
        assert "report" in tokens
        assert "international" in tokens
        assert "committee" in tokens
        assert "the" not in tokens
        assert "is" not in tokens

    def test_clean_text_edge_cases(self):
        assert clean_text("") == ""
        assert clean_text(None) == ""
        assert clean_text("     \n\t   ") == ""


class TestScraper:
    def test_is_url_positive(self):
        assert is_url("https://www.reuters.com/world/article-123") is True
        assert is_url("http://bbc.co.uk/news") is True
        assert is_url("https://apnews.com") is True

    def test_is_url_negative(self):
        assert is_url("WASHINGTON (Reuters) - Lawmakers voted on the bill today.") is False
        assert is_url("") is False
        assert is_url(None) is False
        assert is_url("Just some raw article text without any domain") is False
        assert is_url("not_a_valid_url_at_all") is False

    def test_extract_article_structure(self):
        res = extract_article("http://127.0.0.1:9999/nonexistent-article")
        assert isinstance(res, dict)
        assert "title" in res
        assert "text" in res
        assert "authors" in res
        assert "publish_date" in res
        assert "source_url" in res
        assert "extractor" in res


class TestCredibility:
    def test_trusted_whitelist(self):
        res = analyze_credibility("https://www.reuters.com/world/us/article-1")
        assert res["https"] is True
        assert res["status"] == "Trusted"
        assert res["score"] >= 70
        assert any("Trusted domain" in flag for flag in res["flags"])

    def test_gov_edu_trusted(self):
        res = analyze_credibility("https://cdc.gov/flu/weekly")
        assert res["status"] == "Trusted"
        assert res["score"] >= 70

    def test_blacklisted_domain(self):
        res = analyze_credibility("http://infowars.com/breaking-alert")
        assert res["https"] is False
        assert res["status"] == "Suspicious"
        assert res["score"] <= 40
        assert any("Blacklisted domain" in flag for flag in res["flags"])

    def test_spoofed_domain_and_spam_tld(self):
        res = analyze_credibility("http://abcnews.com.co/viral-story")
        assert res["status"] == "Suspicious"
        assert any("Deceptive double extension" in flag for flag in res["flags"])

        spam_res = analyze_credibility("http://breaking-super-urgent-news.xyz")
        assert spam_res["status"] == "Suspicious"
        assert any("High-spam TLD" in flag for flag in spam_res["flags"])


class TestExplainer:
    def test_linguistic_heuristics_sensational(self):
        raw = "SHOCKING EXPOSED: Secret government cabal uncovered!!! What are they hiding???"
        cleaned = clean_text(raw)
        bullets = generate_explanation(raw, cleaned, None, None, prediction=0)
        assert len(bullets) > 0
        bullet_text = " ".join(bullets)
        assert "Sensational punctuation detected" in bullet_text
        assert "Sensationalist buzzwords detected" in bullet_text

    def test_linguistic_heuristics_metadata(self):
        raw = "Official economic summary report on municipal debt."
        cleaned = clean_text(raw)
        meta = {"authors": ["Jane Doe", "John Smith"], "publish_date": "2026-01-15"}
        bullets = generate_explanation(raw, cleaned, None, None, prediction=1, meta=meta)
        bullet_text = " ".join(bullets)
        assert "Jane Doe" in bullet_text
        assert "2026-01-15" in bullet_text


class TestTrainedModelPipeline:
    def test_saved_artifacts_exist(self):
        vec_file = MODELS_DIR / "tfidf_vectorizer.pkl"
        model_file = MODELS_DIR / "nb_model.pkl"
        assert vec_file.exists()
        assert model_file.exists()
        assert vec_file.stat().st_size > 0
        assert model_file.stat().st_size > 0

    def test_prediction_and_explanation_end_to_end(self):
        vec_file = MODELS_DIR / "tfidf_vectorizer.pkl"
        model_file = MODELS_DIR / "nb_model.pkl"
        vectorizer = joblib.load(vec_file)
        model = joblib.load(model_file)

        # Real test case
        real_raw = "WASHINGTON (Reuters) - The Senate approved bipartisan transportation funding on Thursday."
        real_clean = clean_text(real_raw)
        real_vec = vectorizer.transform([real_clean])
        pred_real = int(model.predict(real_vec)[0])
        assert pred_real == 1
        expl_real = generate_explanation(real_raw, real_clean, vectorizer, model, pred_real)
        assert any("Real / Credible" in b for b in expl_real)

        # Fake test case
        fake_raw = "SHOCKING EXPOSED: Secret miracle cure banned by globalist deep state cabal!!! Wake up patriots ???"
        fake_clean = clean_text(fake_raw)
        fake_vec = vectorizer.transform([fake_clean])
        pred_fake = int(model.predict(fake_vec)[0])
        assert pred_fake == 0
        expl_fake = generate_explanation(fake_raw, fake_clean, vectorizer, model, pred_fake)
        assert any("Fake / Sensationalist" in b for b in expl_fake)
