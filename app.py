"""Flask web application and REST API for Fake News & Website Credibility Analysis."""

import os
from pathlib import Path
from typing import Any, Dict

from flask import Flask, jsonify, render_template, request
import joblib

from utils.text_cleaner import clean_text
from utils.scraper import is_url, extract_article
from utils.credibility import analyze_credibility
from utils.explainer import generate_explanation

app = Flask(__name__)

MODELS_DIR = Path(__file__).resolve().parent / "models"
VEC_PATH = MODELS_DIR / "tfidf_vectorizer.pkl"
MODEL_PATH = MODELS_DIR / "nb_model.pkl"

# Ensure models are loaded or trained on startup
def load_or_train_models():
    """Load model artifacts, training them first if missing."""
    if not VEC_PATH.exists() or not MODEL_PATH.exists():
        print("[App Startup] Model artifacts missing. Launching train.py...")
        from train import train
        train()

    vectorizer = joblib.load(VEC_PATH)
    model = joblib.load(MODEL_PATH)
    return vectorizer, model


vectorizer, model = load_or_train_models()


def analyze_news(user_input: str) -> Dict[str, Any]:
    """
    Unified analysis pipeline that:
      1. Detects whether input is a URL or raw article text.
      2. If URL: scrapes content and evaluates domain credibility.
      3. Blends ML text probability with domain credibility score.
      4. Cleans text, runs TF-IDF vectorization, and predicts probabilities.
      5. Generates human-interpretable linguistic and lexical explanations.
    """
    if not user_input or not isinstance(user_input, str) or not user_input.strip():
        return {
            "error": "Input text or URL cannot be empty.",
            "verdict": "UNKNOWN",
            "confidence": 0.0,
            "probabilities": {"fake": 0.0, "real": 0.0},
            "source_type": "text",
            "credibility": None,
            "explanations": ["No text provided for analysis."],
            "article_meta": {"title": "", "authors": []},
        }

    raw_input = user_input.strip()

    # 1. Detect Source Type
    if is_url(raw_input):
        source_type = "url"
        credibility = analyze_credibility(raw_input)
        article_data = extract_article(raw_input)

        article_meta = {
            "title": article_data.get("title") or "Extracted Web Article",
            "authors": article_data.get("authors") or [],
            "publish_date": article_data.get("publish_date"),
            "source_url": article_data.get("source_url") or raw_input,
        }

        # Text candidate for classification
        extracted_body = article_data.get("text", "").strip()
        if extracted_body:
            raw_text = f"{article_meta['title']}\n\n{extracted_body}"
        else:
            # Fallback to title or URL components if article text blocked
            raw_text = article_meta["title"] if article_meta["title"] else raw_input
    else:
        source_type = "text"
        credibility = None
        article_meta = {
            "title": "Direct Text Submission",
            "authors": [],
            "publish_date": None,
            "source_url": None,
        }
        raw_text = raw_input

    # 2. Text Preprocessing & TF-IDF
    cleaned_text = clean_text(raw_text)

    # If text is too sparse after cleaning, retain fallback tokens
    if not cleaned_text:
        cleaned_text = raw_text.lower()

    vec = vectorizer.transform([cleaned_text])
    probabilities_raw = model.predict_proba(vec)[0]

    # Map classes: 0 = Fake, 1 = Real
    class_0_idx = list(model.classes_).index(0) if 0 in model.classes_ else 0
    class_1_idx = list(model.classes_).index(1) if 1 in model.classes_ else 1

    ml_fake_prob = float(probabilities_raw[class_0_idx]) * 100.0
    ml_real_prob = float(probabilities_raw[class_1_idx]) * 100.0

    # 3. Hybrid Credibility Blending (75% ML / 25% Domain Credibility for URLs)
    if source_type == "url" and credibility:
        cred_score = float(credibility["score"])  # 0 to 100 (100 = most credible)
        
        # Weighted blend
        blended_real = (0.75 * ml_real_prob) + (0.25 * cred_score)
        blended_fake = 100.0 - blended_real

        fake_pct = round(max(0.0, min(100.0, blended_fake)), 1)
        real_pct = round(max(0.0, min(100.0, blended_real)), 1)

        # Force sum to 100.0
        fake_pct = round(100.0 - real_pct, 1)

        if real_pct >= 50.0:
            verdict = "REAL"
            confidence = real_pct
            prediction_class = 1
        else:
            verdict = "FAKE"
            confidence = fake_pct
            prediction_class = 0
    else:
        fake_pct = round(ml_fake_prob, 1)
        real_pct = round(100.0 - fake_pct, 1)

        if real_pct >= fake_pct:
            verdict = "REAL"
            confidence = real_pct
            prediction_class = 1
        else:
            verdict = "FAKE"
            confidence = fake_pct
            prediction_class = 0

    # 4. Generate Explanations
    explanations = generate_explanation(
        raw_text=raw_text,
        cleaned_text=cleaned_text,
        vectorizer=vectorizer,
        model=model,
        prediction=prediction_class,
        meta=article_meta if source_type == "url" else None,
    )

    # Append domain credibility notes for URL sources
    if source_type == "url" and credibility:
        status_flag = f"Website Credibility Rating: {credibility['status']} (Domain Trust Score: {credibility['score']}/100)."
        explanations.insert(1, status_flag)

    return {
        "verdict": verdict,
        "confidence": confidence,
        "probabilities": {
            "fake": fake_pct,
            "real": real_pct,
        },
        "source_type": source_type,
        "credibility": credibility,
        "explanations": explanations,
        "article_meta": article_meta,
    }


@app.route("/", methods=["GET"])
def index():
    """Render the obsidian dark-mode web application."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """Handle standard form submission or JSON for web UI."""
    user_input = ""
    if request.is_json:
        data = request.get_json() or {}
        user_input = data.get("news_input") or data.get("input", "")
    else:
        user_input = request.form.get("news_input", "")

    result = analyze_news(user_input)

    # Return JSON if explicitly requested by client accept header
    if request.headers.get("Accept") == "application/json" or request.is_json:
        return jsonify(result)

    return render_template("index.html", result=result, submitted_text=user_input)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """REST API endpoint returning structured analysis payload."""
    data = request.get_json(silent=True) or {}
    user_input = data.get("input") or data.get("news_input", "")

    if not user_input:
        return jsonify({
            "error": "Field 'input' is required in JSON payload.",
            "verdict": "ERROR",
            "confidence": 0.0,
            "probabilities": {"fake": 0.0, "real": 0.0},
            "source_type": "unknown",
            "credibility": None,
            "explanations": ["Empty payload provided."],
            "article_meta": {"title": "", "authors": []},
        }), 400

    result = analyze_news(user_input)
    return jsonify(result), 200


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
