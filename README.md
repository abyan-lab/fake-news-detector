# VeritasAI — Fake News Detection & Website Credibility Analysis

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Framework-Flask-black.svg)](https://flask.palletsprojects.com/)
[![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-orange.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

**VeritasAI** is a production-grade machine learning and web intelligence platform designed to detect misinformation, deceptive clickbait, and suspicious publisher domains. It combines natural language processing (NLP), class-conditional probability modeling, and real-time website credibility scoring into a unified, explainable interface.

**Author:** Abyan Ud Din

---

## 🚀 Key Features

- **Sublinear TF-IDF (1, 2) N-Grams**: Preprocesses and extracts vocabulary features across unigrams and bigrams with sublinear term-frequency scaling up to 15,000 features.
- **Multinomial Naive Bayes Classifier**: High-speed, calibrated probabilistic text classification with Laplace smoothing ($\alpha=0.1$) trained to distinguish formal journalistic reporting from sensationalist misinformation.
- **Hybrid Website Credibility Scoring**: Real-time domain validation pipeline evaluating:
  - **HTTPS Protocol**: Cryptographic encryption verification (`+15 pts` vs. `-15 pts`).
  - **Institutional Whitelist**: Verified trust ranking for established global news wire agencies and official `.gov` / `.edu` domains (`+35 pts`).
  - **Known Misinformation Blacklist**: Automatic severe penalty (`-45 pts`) for cataloged conspiracy and fake news publishers.
  - **Domain Spoofing & Spam Mitigation**: Heuristic detection of deceptive double extensions (e.g. `.com.co`), brand impersonation, excessive hyphens, and high-spam TLDs (`.xyz`, `.top`, `.click`).
- **Explainable AI (XAI)**:
  - **Feature Log-Probability Salience**: Computes exact Naive Bayes feature log-probability differentials to highlight the strongest lexical signals driving the verdict.
  - **Linguistic Heuristics**: Flags uppercase buzzwords (`BREAKING`, `SHOCKING`, `EXPOSED`), repetitive punctuation (`!!!`, `???`), missing author bylines, and brevity anomalies.
- **REST API & Obsidian Dark-Mode Frontend**: Includes an asynchronous web dashboard styled with glassmorphism cards in obsidian dark-mode (`#0B0F19`), complete with interactive probability meters and full JSON API support.

---

## 🛠️ Tech Stack

- **Backend / API**: Python 3.10+, Flask, Gunicorn
- **Machine Learning & NLP**: Scikit-Learn, NumPy, Pandas, NLTK, Joblib
- **Web Scraping & Extraction**: Newspaper3k, BeautifulSoup4, LXML, Requests
- **Testing & Quality Assurance**: Pytest
- **Frontend**: Vanilla JavaScript (ES6+), HTML5, CSS3 Glassmorphism

---

## 📂 Project Directory Structure

```text
fake-news-detector/
├── .gitignore                      # Git exclusion rules
├── requirements.txt                # Production Python dependencies
├── train.py                        # Model training and artifact serialization script
├── app.py                          # Flask application & REST API
├── test_app.py                     # API and integration test suite
├── data/
│   └── .gitkeep                    # Target folder for Kaggle ISOT dataset CSVs
├── models/
│   ├── .gitkeep
│   ├── tfidf_vectorizer.pkl        # Serialized TF-IDF n-gram vectorizer
│   └── nb_model.pkl                # Serialized Multinomial Naive Bayes model
├── static/
│   ├── css/
│   │   └── style.css               # Obsidian dark-mode stylesheet
│   └── js/
│       └── main.js                 # Dynamic UI controller & API client
├── templates/
│   └── index.html                  # Main dashboard template
├── tests/
│   └── test_utils.py               # Unit tests for text cleaning, scraping, credibility
└── utils/
    ├── __init__.py                 # Utilities module index
    ├── text_cleaner.py             # Normalization, regex cleaning, and stopword removal
    ├── scraper.py                  # URL detection and resilient web article extraction
    ├── credibility.py              # Domain trust, HTTPS, and spoofing heuristics
    └── explainer.py                # XAI linguistic heuristics & TF-IDF term salience
```

---

## ⚡ Quickstart Installation

### 1. Clone the Repository
```bash
git clone https://github.com/abyan-lab/fake-news-detector.git
cd fake-news-detector
```

### 2. Set Up Virtual Environment & Dependencies
```bash
# Create and activate virtual environment
python -m venv .venv

# Windows:
.venv\Scripts\activate

# macOS / Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Train the Model
```bash
python train.py
```
> **Note**: If `data/True.csv` and `data/Fake.csv` are not placed in `data/`, the pipeline automatically generates a balanced 200-sample fallback corpus of realistic Reuters dispatches and sensationalist articles so the models train and serialize immediately out-of-the-box.

### 4. Run the Web Application
```bash
python app.py
```
Open your browser and navigate to **`http://127.0.0.1:5000`**.

---

## 📊 Kaggle ISOT Dataset Setup (Optional Full Training)

To train on the complete 44,000+ article **ISOT Fake News Dataset** from Kaggle:

1. Download `True.csv` and `Fake.csv` from the [Kaggle ISOT Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset).
2. Place both CSV files into the `data/` directory:
   ```text
   data/
   ├── True.csv
   └── Fake.csv
   ```
3. Re-run `python train.py`. The training script will detect the full dataset, clean all entries, fit the TF-IDF vocabulary across the complete corpus, and update the serialized `.pkl` models.

---

## 🧪 Running the Automated Test Suite

Run all 20 unit and integration tests across the API, utilities, and models:

```bash
pytest -v
```

All tests validate:
- Root template rendering (`GET /`)
- REST prediction endpoint (`POST /api/predict`) with real and fake samples
- Website credibility scoring engine (HTTPS, whitelists, blacklists, spoofed domains)
- Linguistic explainability heuristics and Naive Bayes feature extraction

---

## 📡 REST API Documentation

### Analyze Article or URL

**Endpoint:** `POST /api/predict`  
**Headers:** `Content-Type: application/json`

#### Request Payload:
```json
{
  "input": "https://www.reuters.com/world/us/infrastructure-bill-passed"
}
```
*(You can also pass raw article text directly into the `"input"` field).*

#### Example `curl` Command:
```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"input": "WASHINGTON (Reuters) - Lawmakers voted overwhelmingly on Thursday to approve a comprehensive infrastructure funding package aimed at modernizing roads, public transit, and municipal water systems nationwide."}'
```

#### Response Payload (`200 OK`):
```json
{
  "verdict": "REAL",
  "confidence": 98.4,
  "probabilities": {
    "fake": 1.6,
    "real": 98.4
  },
  "source_type": "text",
  "credibility": null,
  "explanations": [
    "Model Verdict: Classified as Real / Credible based on trained lexical patterns.",
    "Lexical credibility indicators: The vocabulary features ['infrastructure', 'reuters', 'modernizing', 'transportation'] strongly align with verified journalistic reporting in the training corpus.",
    "Substantial article length (42 words): Narrative provides journalistic structure and investigative depth."
  ],
  "article_meta": {
    "title": "Direct Text Submission",
    "authors": [],
    "publish_date": null,
    "source_url": null
  }
}
```

---

## 👤 Author

Developed by **Abyan Ud Din**.
EOF
