# ============================================================
# CYBERBULLYING DETECTION USING MACHINE LEARNING (CYBERML)
# ============================================================

import os
import re
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

# ============================================================
# 1. Dataset Loading & Validation
# ============================================================

def load_dataset():
    """Load dataset from available file paths and clean basic missing values."""
    csv_paths = ["cyberbullying_tweets.csv", "cyber.csv"]
    filepath = next((p for p in csv_paths if os.path.exists(p)), None)

    if not filepath:
        raise FileNotFoundError("Could not find cyberbullying_tweets.csv or cyber.csv in current directory.")

    print(f"Loading dataset from: '{filepath}'...")
    df = pd.read_csv(filepath)

    required_columns = ["tweet_text", "cyberbullying_type"]
    if not all(col in df.columns for col in required_columns):
        raise ValueError(f"Dataset must contain columns: {required_columns}")

    # Drop missing and empty values
    df = df[required_columns].dropna().copy()
    df["tweet_text"] = df["tweet_text"].astype(str).str.strip()
    df["cyberbullying_type"] = df["cyberbullying_type"].astype(str).str.strip()
    df = df[df["tweet_text"] != ""]

    # Deduplicate exact text-label pairs
    df = df.drop_duplicates(subset=["tweet_text", "cyberbullying_type"])

    print(f"Dataset loaded successfully: {df.shape[0]:,} samples.")
    print("\nClass Distribution:")
    for cat, count in df["cyberbullying_type"].value_counts().items():
        print(f"  • {cat:<22}: {count:>5,}")

    return df

# ============================================================
# 2. Text Preprocessing
# ============================================================

def clean_text(text):
    """Clean and normalize raw tweet text for NLP model."""
    text = str(text).lower()

    # Replace URLs and user mentions with generic tokens
    text = re.sub(r"http\S+|www\S+", " URL ", text)
    text = re.sub(r"@\w+", " USER ", text)

    # Keep hashtag keyword content (e.g. #bullying -> bullying)
    text = re.sub(r"#(\w+)", r"\1", text)

    # Normalize repeated character elongations (e.g. 'soooo' -> 'soo')
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)

    # Remove non-alphanumeric symbols except apostrophes
    text = re.sub(r"[^a-z0-9\s']", " ", text)

    # Collapse extra whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ============================================================
# 3. Model Pipeline Definition
# ============================================================

def build_pipeline():
    """Construct a leakage-free TF-IDF + Logistic Regression pipeline."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True,
            stop_words="english",
        )),
        ("classifier", LogisticRegression(
            C=1.0,
            max_iter=1500,
            class_weight="balanced",
            random_state=42,
        )),
    ])

# ============================================================
# 4. Conversational Safeguard
# ============================================================

COMMON_BENIGN_PATTERNS = [
    r"^(hello|hi|hey|greetings|welcome|yo|sup)\b",
    r"^(good\s+(morning|afternoon|evening|night|day))\b",
    r"\b(how\s+are\s+you|how\s+do\s+you\s+do|nice\s+to\s+meet\s+you|pleased\s+to\s+meet\s+you)\b",
    r"^(i\s+am|my\s+name\s+is|this\s+is)\s+[a-z]+$",
    r"^(hello|hi|hey)\s+(i\s+am|my\s+name\s+is|this\s+is)\s+[a-z]+$",
]

THREAT_PATTERNS = [
    r"\b(i\s*will|i\'ll|im\s*gonna|i\s*am\s*going\s*to)\s+(kill|murder|stab|hurt|destroy|hunt|beat)\b",
    r"\b(i\s*will|i\'ll|im\s*gonna|i\s*am\s*going\s*to)\s+shoot\s+(you|u|if|your|them|everyone|someone|at)\b",
    r"\b(shoot|kill|murder|stab|beat)\s+(you|u|your|him|her|them)\b",
    r"\b(shoot|kill)\s+if\s+(you|u)\b",
    r"\b(go\s+kill\s+yourself|kys|die\s+in\s+a\s+fire|slit\s+your\s+wrists)\b",
    r"\b(delete\s+(this|it)\s+or\s+(i\s+will|else|i\'ll))\b",
    r"\b(put\s+a\s+bullet\s+in)\b",
]

def is_violent_threat(text):
    """Check if the text contains explicit threats of violence, harm, or coercion."""
    cleaned = text.lower().strip()
    return any(re.search(pat, cleaned) for pat in THREAT_PATTERNS)

def is_benign_conversational(text):
    """Check if the text is a standard polite greeting or personal introduction."""
    cleaned = text.lower().strip()
    cleaned_no_punct = re.sub(r"[^a-z\s]", " ", cleaned)
    cleaned_no_punct = re.sub(r"\s+", " ", cleaned_no_punct).strip()
    return any(re.search(pat, cleaned_no_punct) for pat in COMMON_BENIGN_PATTERNS)

def predict_single(pipeline, text):
    """Predict class and probabilities with confidence thresholding and guardrails."""
    cleaned = clean_text(text)
    if not cleaned:
        return "not_cyberbullying", 1.0, {}

    classes = pipeline.classes_

    # Priority Check: Detect explicit violent threats / coercion / harassment
    if is_violent_threat(text):
        if "other_cyberbullying" in classes:
            target_idx = list(classes).index("other_cyberbullying")
            probabilities = np.full(len(classes), 0.01)
            probabilities[target_idx] = 0.95
            probabilities = probabilities / probabilities.sum()
            prob_dict = {cls: float(p) for cls, p in zip(classes, probabilities)}
            return "other_cyberbullying", float(probabilities[target_idx]), prob_dict

    probabilities = pipeline.predict_proba([cleaned])[0].copy()
    idx = int(np.argmax(probabilities))
    pred = classes[idx]
    confidence = float(probabilities[idx])

    # Guardrail 1: Harmless conversational greetings
    if is_benign_conversational(text):
        if "not_cyberbullying" in classes:
            not_cb_idx = list(classes).index("not_cyberbullying")
            if confidence < 0.85:
                pred = "not_cyberbullying"
                probabilities[not_cb_idx] = max(probabilities[not_cb_idx], 0.90)
                probabilities = probabilities / probabilities.sum()
                confidence = float(probabilities[not_cb_idx])

    # Guardrail 2: Low-confidence catch-all category
    if pred == "other_cyberbullying" and confidence < 0.52:
        if "not_cyberbullying" in classes:
            pred = "not_cyberbullying"
            not_cb_idx = list(classes).index("not_cyberbullying")
            confidence = float(probabilities[not_cb_idx])

    prob_dict = {cls: float(p) for cls, p in zip(classes, probabilities)}
    return pred, confidence, prob_dict

# ============================================================
# 5. Training & Evaluation Flow
# ============================================================

def train_and_evaluate():
    # 1. Load data
    df = load_dataset()

    # 2. Clean features
    print("\nCleaning text data...")
    df["clean_text"] = df["tweet_text"].apply(clean_text)

    X = df["clean_text"]
    y = df["cyberbullying_type"]

    # 3. Train-test split (BEFORE vectorization to avoid data leakage)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    print(f"Training samples: {len(X_train):,} | Testing samples: {len(X_test):,}")

    # 4. Train pipeline
    print("\nTraining TF-IDF + Logistic Regression model...")
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    # 5. Evaluate
    print("\nEvaluating model performance...")
    y_pred = pipeline.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

    print("\n" + "=" * 55)
    print("                MODEL PERFORMANCE               ")
    print("=" * 55)
    print(f"  • Accuracy     : {acc:.2%}")
    print(f"  • Macro Precision: {prec:.2%}")
    print(f"  • Macro Recall : {rec:.2%}")
    print(f"  • Macro F1 Score: {f1:.2%}")
    print("=" * 55)

    print("\nDetailed Classification Report:\n")
    print(classification_report(y_test, y_pred, digits=4, zero_division=0))

    # 6. Save model
    os.makedirs("models", exist_ok=True)
    model_path = "models/cyberml_model.pkl"
    joblib.dump(pipeline, model_path)
    print(f"Trained model saved to: '{model_path}'")

    return pipeline

# ============================================================
# 6. Interactive CLI
# ============================================================

def interactive_cli(pipeline):
    print("\n" + "=" * 55)
    print("       CYBERBULLYING DETECTION SYSTEM READY      ")
    print("         Type any sentence to test, or 'exit'    ")
    print("=" * 55)

    while True:
        try:
            user_input = input("\nEnter a sentence: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting...")
            break

        if not user_input:
            continue
        if user_input.lower() in ["exit", "quit", "q"]:
            print("Exiting cyberml...")
            break

        pred, conf, prob_dict = predict_single(pipeline, user_input)
        is_safe = pred.lower() in ["not_cyberbullying", "not cyberbullying"]
        status_tag = "✅ SAFE" if is_safe else "⚠️ FLAGGED"
        pred_label = pred.replace("_", " ").title()

        print(f"\nResult     : {status_tag} [{pred_label}]")
        print(f"Confidence : {conf:.1%}")
        print("Class Probabilities:")
        sorted_probs = sorted(prob_dict.items(), key=lambda x: x[1], reverse=True)
        for cat, prob in sorted_probs:
            bar = "█" * int(prob * 25)
            print(f"  • {cat:<22}: {prob:>6.1%} {bar}")

# ============================================================
# Main Entry Point
# ============================================================

if __name__ == "__main__":
    trained_pipeline = train_and_evaluate()
    interactive_cli(trained_pipeline)
