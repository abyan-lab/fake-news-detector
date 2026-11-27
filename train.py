"""Model training pipeline for Fake News Detection.

Trains a Multinomial Naive Bayes classifier on TF-IDF features using the Kaggle ISOT
dataset (True.csv / Fake.csv) if present, or automatically generates a realistic
200-sample balanced corpus (Reuters-style vs. sensationalist clickbait) so the model
trains immediately out-of-the-box.
"""

import os
import sys
import random
from pathlib import Path
from typing import Tuple

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

from utils.text_cleaner import clean_text


DATA_DIR = Path(__file__).resolve().parent / "data"
MODELS_DIR = Path(__file__).resolve().parent / "models"


def generate_fallback_corpus() -> pd.DataFrame:
    """
    Generates a realistic 200-sample balanced dataset (100 Real, 100 Fake)
    covering politics, economics, science, healthcare, and international relations.
    """
    random.seed(42)

    # 100 Authentic Reuters-style news articles (Label 1)
    real_cities = ["WASHINGTON (Reuters)", "LONDON (Reuters)", "GENEVA (Reuters)", "TOKYO (Reuters)",
                   "BRUSSELS (Reuters)", "BERLIN (Reuters)", "BEIJING (Reuters)", "PARIS (Reuters)",
                   "OTTAWA (Reuters)", "CANBERRA (Reuters)"]
    
    real_topics = [
        ("Senate passes bipartisan infrastructure legislation",
         "Lawmakers voted overwhelmingly on Thursday to approve a comprehensive infrastructure funding package aimed at modernizing roads, public transit, and municipal water systems nationwide. Federal transportation officials praised the legislative breakthrough, stating that the long-term appropriations will support commercial freight logistics and municipal grid resilience over the coming decade."),
        ("Central bank maintains benchmark interest rates amidst steady economic expansion",
         "Monetary policy policymakers concluded their two-day economic symposium by voting unanimously to maintain current overnight borrowing rates. Economic indicators released earlier this week demonstrated durable labor market growth alongside stabilizing consumer price indices, reducing immediate pressure for rate adjustments according to senior financial analysts."),
        ("Global health consortium publishes clinical trial findings on pediatric vaccines",
         "Epidemiologists and medical researchers released peer-reviewed phase three trial results in a major medical journal on Wednesday, documenting durable immunological responses and rigorous safety profiles across multiple geographic test cohorts. Independent health regulators affirmed the study methodology adheres strictly to international clinical standards."),
        ("International climate summit delegates finalize framework on carbon measurement",
         "Environmental ministers representing over sixty nations concluded bilateral negotiations on Saturday, establishing a standardized accounting framework for tracking industrial greenhouse emissions. The treaty requires member states to submit verified third-party audit reports detailing energy sector transitions and conservation initiatives."),
        ("Technology regulators announce updated privacy guidelines for enterprise software",
         "Federal consumer protection commissioners issued comprehensive compliance advisories regarding autonomous data processing and cross-border commercial telecommunications. Enterprise industry representatives welcomed the regulatory clarity, noting that uniform standards foster predictable market competition and consumer confidence."),
        ("Space exploration agency confirms scheduled launch of solar observation probe",
         "Aerospace engineers and mission controllers completed final cryogenic fueling rehearsals at the seaside launch complex ahead of next week's orbital insertion mission. The scientific payload carries advanced spectrometers designed to monitor coronal mass ejections and deep-space radiation patterns."),
        ("Treasury department reports steady growth in export manufacturing indices",
         "Quarterly trade balance data published on Tuesday indicated robust foreign demand for advanced industrial machinery and agricultural exports. Commercial trade delegates attributed the gains to enhanced maritime freight capacity and supply chain stabilization across primary shipping corridors."),
        ("Supreme Court delivers ruling on municipal environmental zoning authorities",
         "The high court issued a 7-2 majority decision clarifying the scope of local regulatory oversight regarding industrial groundwater discharges. Legal scholars observed that the precedent affirms municipal jurisdiction while preserving uniform statutory standards established under federal environmental legislation."),
        ("Diplomatic envoys convene multilateral talks on maritime navigation protocols",
         "Senior diplomatic delegations gathered at the neutral port facility on Monday to renew cooperative security arrangements governing international shipping lanes. Both parties signed formal memoranda pledging coordinated search-and-rescue operations and regular communications between naval task forces."),
        ("National science foundation awards research grants for semiconductor physics",
         "Academic institutions and private research laboratories received multi-year federal research allocations dedicated to developing next-generation microelectronic substrates and low-power computing architectures. Project coordinators emphasized the strategic necessity of sustaining domestic research talent.")
    ]

    real_samples = []
    sample_id = 0
    while len(real_samples) < 100:
        city = random.choice(real_cities)
        title_base, text_base = random.choice(real_topics)
        sample_id += 1
        variation = f"Official spokesperson confirmed details during a scheduled press briefing. {text_base} Further updates are expected following committee reviews next quarter."
        real_samples.append({
            "title": f"{title_base} - Dispatch #{sample_id}",
            "text": f"{city} - {variation}",
            "label": 1
        })

    # 100 Sensationalist clickbait / misinformation articles (Label 0)
    fake_topics = [
        ("SHOCKING EXPOSED: Secret Deep State plot uncovered by whistleblowers!",
         "You will not believe what mainstream media is desperately hiding from the public! Top secret documents allegedly leaked by patriotic insiders prove an underground globalist cabal has been staging false flags to seize total control. Wake up before it is too late! Share this everywhere before big tech censors it completely!"),
        ("BREAKING: Miracle herb cures all diseases overnight but doctors are SILENCED!",
         "Big Pharma does not want you to know this simple ancient kitchen remedy that instantly eliminates cancer, diabetes, and heart disease in just 24 hours! Greedy pharmaceutical executives are bribing corrupt officials to ban this miraculous all-natural discovery! Order your emergency supply right now before they shut down our servers!"),
        ("URGENT WARNING: Dangerous chemical sprayed secretly from commercial planes!",
         "Shocking undercover footage has finally exposed the truth about chemtrails! Scientists who dared to speak out have mysteriously vanished without a trace! They are using mind-altering compounds to control the population and keep everyone docile! Look up at the sky and see the undeniable proof for yourself!"),
        ("BOMBSHELL: Proof that ancient aliens built government underground bunker network!",
         "Unbelievable eyewitness testimony reveals secret military bases where world leaders meet with extraterrestrial commanders every solstice! The official space programs are all fake CGI simulations designed to distract you from the truth! Patriots must unite against this massive interdimensional coverup!"),
        ("EXPOSED: Massive financial collapse planned for this Friday by global bankers!",
         "They want you broke and dependent! Insiders leak catastrophic banking collapse blueprint that will erase all personal savings accounts overnight! Withdraw every dollar immediately and convert all your assets into our exclusive commemorative survival coins before the banks lock their doors forever!"),
        ("SCANDAL: Prominent politician secretly replaced by robotic clone double!",
         "Look closely at the earlobes and speech glitches in recent press videos! Whistleblowers from the cloning laboratory have come forward with jaw-dropping photographic evidence! The mainstream corrupt press refuses to air the undeniable truth because they are completely compromised!"),
        ("THEY DON'T WANT YOU TO KNOW: Hidden frequency in mobile towers alters human DNA!",
         "Emergency bulletin! High-frequency radiation towers are secretly emitting hypnotic frequencies that rewrite cellular memory and induce obedient behavior! Protect your family with our copper-shielded wellness pendants before government mandates make compliance mandatory!"),
        ("UNBELIEVABLE: Secret Antarctic pyramid discovered beneath melting ice wall!",
         "Military satellites have captured images of an enormous ancient golden pyramid hidden behind the forbidden ice barricades of Antarctica! World governments have dispatched armed naval fleets to prevent civilian explorers from discovering humanity's true extraterrestrial origins!"),
        ("CONFIRMED: Tap water additive is designed to suppress psychic abilities!",
         "Holistic researchers uncover shocking laboratory analyses proving common municipal water additives are actually synthetic pineal gland calcification agents! Drink only our distilled vortex water to restore your supernatural sixth sense and unlock hidden spiritual power!"),
        ("SHOCKING BOMBSHELL: Time traveler from 2085 warns of impending global cataclysm!",
         "A mysterious figure claiming to be an operative from the future has surfaced with terrifying predictions and undeniable classified coordinates! Everything they told us about timeline stability was a deliberate lie! Read the leaked prophecies before government agents confiscate this page!")
    ]

    fake_samples = []
    fake_id = 0
    while len(fake_samples) < 100:
        title_base, text_base = random.choice(fake_topics)
        fake_id += 1
        variation = f"{text_base} !!! Don't let them silence the truth! ALERT #{fake_id}: SPREAD THIS VIRAL MESSAGE NOW! ???"
        fake_samples.append({
            "title": f"{title_base} [ALERT #{fake_id}]",
            "text": variation,
            "label": 0
        })

    all_data = real_samples + fake_samples
    df = pd.DataFrame(all_data)
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    return df


def load_dataset() -> Tuple[pd.DataFrame, bool]:
    """
    Loads dataset from True.csv and Fake.csv in data/ if available.
    Otherwise generates and returns the built-in fallback corpus.
    """
    true_csv = DATA_DIR / "True.csv"
    fake_csv = DATA_DIR / "Fake.csv"

    if true_csv.exists() and fake_csv.exists():
        print(f"[Dataset] Found full dataset files: '{true_csv.name}' and '{fake_csv.name}'. Loading...")
        df_true = pd.read_csv(true_csv)
        df_fake = pd.read_csv(fake_csv)

        # Label: Real = 1, Fake = 0
        df_true["label"] = 1
        df_fake["label"] = 0

        # Combine title and text if present
        for df in (df_true, df_fake):
            if "text" in df.columns and "title" in df.columns:
                df["content"] = df["title"].fillna("") + " " + df["text"].fillna("")
            elif "text" in df.columns:
                df["content"] = df["text"].fillna("")
            elif "title" in df.columns:
                df["content"] = df["title"].fillna("")
            else:
                df["content"] = df.iloc[:, 0].astype(str)

        combined = pd.concat([df_true[["content", "label"]], df_fake[["content", "label"]]], ignore_index=True)
        combined = combined.sample(frac=1.0, random_state=42).reset_index(drop=True)
        print(f"[Dataset] Loaded {len(combined)} total samples ({len(df_true)} Real, {len(df_fake)} Fake).")
        return combined, True
    else:
        print("=" * 70)
        print("[NOTICE] Kaggle ISOT dataset CSVs (True.csv / Fake.csv) not found in 'data/'.")
        print("To train on the complete 44,000+ article ISOT dataset, download and drop:")
        print(f"  -> '{DATA_DIR / 'True.csv'}'")
        print(f"  -> '{DATA_DIR / 'Fake.csv'}'")
        print("Using built-in balanced 200-sample fallback corpus for immediate training.")
        print("=" * 70)

        fallback_df = generate_fallback_corpus()
        fallback_df["content"] = fallback_df["title"] + " " + fallback_df["text"]
        return fallback_df[["content", "label"]], False


def train():
    """Execute model training, validation, and artifact persistence."""
    print("\n--- Step 1: Loading Dataset ---")
    df, is_kaggle = load_dataset()

    print(f"\n--- Step 2: Cleaning Text ({len(df)} samples) ---")
    df["cleaned"] = df["content"].apply(clean_text)

    # Filter out empty or whitespace-only records
    df = df[df["cleaned"].str.strip().str.len() > 0].reset_index(drop=True)
    print(f"Preprocessed {len(df)} valid text samples.")

    X = df["cleaned"].values
    y = df["label"].values

    print("\n--- Step 3: Stratified 80/20 Train-Test Split ---")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Training set: {len(X_train)} samples | Testing set: {len(X_test)} samples")

    print("\n--- Step 4: TF-IDF Vectorization ---")
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=15000,
        sublinear_tf=True
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    print(f"TF-IDF matrix shape: {X_train_vec.shape} (Vocabulary size: {len(vectorizer.vocabulary_)})")

    print("\n--- Step 5: Training Multinomial Naive Bayes Classifier ---")
    model = MultinomialNB(alpha=0.1)
    model.fit(X_train_vec, y_train)

    print("\n--- Step 6: Model Evaluation ---")
    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy Score: {acc * 100:.2f}%")

    print("\nClassification Report:")
    target_names = ["Fake (0)", "Real (1)"]
    print(classification_report(y_test, y_pred, target_names=target_names))

    print("Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(f"             Predicted Fake    Predicted Real")
    print(f"Actual Fake:      {cm[0, 0]:<14} {cm[0, 1]}")
    print(f"Actual Real:      {cm[1, 0]:<14} {cm[1, 1]}")

    print("\n--- Step 7: Saving Model Artifacts ---")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    vec_path = MODELS_DIR / "tfidf_vectorizer.pkl"
    model_path = MODELS_DIR / "nb_model.pkl"

    joblib.dump(vectorizer, vec_path)
    joblib.dump(model, model_path)

    print(f"Saved TF-IDF Vectorizer -> '{vec_path}' ({os.path.getsize(vec_path)} bytes)")
    print(f"Saved Naive Bayes Model  -> '{model_path}' ({os.path.getsize(model_path)} bytes)")
    print("\n[SUCCESS] Model training and serialization complete.")


if __name__ == "__main__":
    train()
