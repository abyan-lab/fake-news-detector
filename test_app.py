"""Automated test suite for VeritasAI Flask application and REST API."""

import pytest
from app import app
from utils.credibility import analyze_credibility


@pytest.fixture
def client():
    """Create Flask test client."""
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def test_index_route(client):
    """1. GET / returns HTTP 200 and loads obsidian UI HTML."""
    response = client.get("/")
    assert response.status_code == 200
    assert b"VeritasAI" in response.data
    assert b"Analyze News &amp; Verify Source" in response.data or b"Analyze News & Verify Source" in response.data


def test_api_predict_reuters_real(client):
    """2. POST /api/predict with realistic Reuters-style news text returns valid JSON with 'REAL' or 'FAKE' and probabilities summing to 100."""
    payload = {
        "input": "WASHINGTON (Reuters) - Lawmakers voted overwhelmingly on Thursday to approve a comprehensive infrastructure funding package aimed at modernizing roads, public transit, and municipal water systems nationwide."
    }
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 200

    data = response.get_json()
    assert isinstance(data, dict)
    assert data["verdict"] in ("REAL", "FAKE")
    assert data["verdict"] == "REAL"
    assert "probabilities" in data
    fake_prob = data["probabilities"]["fake"]
    real_prob = data["probabilities"]["real"]
    assert pytest.approx(fake_prob + real_prob, 0.1) == 100.0
    assert data["confidence"] > 50.0
    assert data["source_type"] == "text"


def test_api_predict_clickbait_fake(client):
    """3. POST /api/predict with clickbait fake news ('BREAKING SHOCKING SECRET!!!') returns 'FAKE' and non-empty explanations."""
    payload = {
        "input": "BREAKING SHOCKING SECRET!!! You will not believe what mainstream media is desperately hiding from the public! Top secret documents allegedly leaked by whistleblowers prove an underground globalist cabal has been staging false flags! Wake up before it is too late! ???"
    }
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 200

    data = response.get_json()
    assert data["verdict"] == "FAKE"
    assert "explanations" in data
    assert isinstance(data["explanations"], list)
    assert len(data["explanations"]) > 0

    # Verify linguistic heuristics were triggered
    explanation_text = " ".join(data["explanations"])
    assert "Sensational" in explanation_text or "buzzwords" in explanation_text or "punctuation" in explanation_text


def test_analyze_credibility_domains():
    """4. analyze_credibility correctly scores https://www.reuters.com/... as 'Trusted' and http://infowars.com/... as 'Suspicious'."""
    reuters_res = analyze_credibility("https://www.reuters.com/world/us/infrastructure-bill-vote")
    assert reuters_res["status"] == "Trusted"
    assert reuters_res["score"] >= 70
    assert reuters_res["https"] is True
    assert any("Trusted domain" in flag for flag in reuters_res["flags"])

    infowars_res = analyze_credibility("http://infowars.com/breaking-conspiracy-update")
    assert infowars_res["status"] == "Suspicious"
    assert infowars_res["score"] <= 40
    assert infowars_res["https"] is False
    assert any("Blacklisted domain" in flag for flag in infowars_res["flags"])


def test_api_predict_empty_payload(client):
    """Test error handling for empty payload."""
    response = client.post("/api/predict", json={})
    assert response.status_code == 400
    data = response.get_json()
    assert "error" in data


def test_predict_form_post(client):
    """Test traditional POST /predict endpoint."""
    response = client.post("/predict", data={"news_input": "Central bank maintains benchmark rates amidst steady growth."})
    assert response.status_code == 200
    assert b"VeritasAI" in response.data
