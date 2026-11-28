import os
import re
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

from sklearn.metrics import(
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix

)


# ---------------------------------
# 1. Create directories
# ---------------------------------

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# ---------------------------------
# 2. Load dataset
# ---------------------------------

df = pd.read_csv("cyberbullying_tweets.csv")
required_columns = ["tweet_text", "cyberbullying_type"]

if not all(col in df.columns for col in required_columns):
    raise ValueError("Dataset must contain tweet_text and cyberbullying_type")

df = df[required_columns].dropna().copy()

df["tweet_text"] = df["tweet_text"].astype(str)
df["cyberbullying_type"] = df["cyberbullying_type"].astype(str)


# Remove empty text
df = df[df["tweet_text"].str.strip() != ""] 

# Remove exact duplicate text-label pairs
df = df.drop_duplicates(subset=["tweet_text", "cyberbullying_type"])

print("Dataset shape:", df.shape)
print("\nClass distribution:")
print(df["cyberbullying_type"].value_counts())

# ---------------------------------
# 3. Text preprocessing
# ---------------------------------
def clean_text(text):

    text=text.lower()

    text = re.sub(r"http\S+|www\S+", "URL", text)

    text = re.sub(r"@\w+", "USER", text)

    text = re.sub(r"#(\w+)", r"\1", text)

    text = re.sub(r"(.)\1{2,}", r"\1\1", text)

    text = re.sub(r"[^a-z0-9\s']", " ", text)

    text = re.sub(r"\s+", " ", text).strip()

    return text


df["tweet_text"] = df["tweet_text"].apply(clean_text)

# ---------------------------------
# 4. Features & labels
# ---------------------------------

X = df["tweet_text"]
y = df["cyberbullying_type"]

# ---------------------------------
# 5. Train-test split
# ---------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)
# ---------------------------------
# 6. Define ML models
# ---------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1500,
        class_weight="balanced"
    ),

    "Naive Bayes": MultinomialNB(
        alpha=0.5
    ),

    "LinearSVM": CalibratedClassifierCV(
        estimator=LinearSVC(
            class_weight="balanced",
            random_state=42
        ),
        cv=3
    )
}

results = {}
trained_models = {}

# ---------------------------------
# 7. Train and evaluate
# ---------------------------------

for name, classifier in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline([

        ("tfidf", TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True
        )),

        ("classifier", classifier)

    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test, predictions,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_test, predictions,
        average="macro",
        zero_division=0
    )

    results[name] = {
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "macro_f1": round(float(f1), 4)
    }

    trained_models[name] = pipeline

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {f1:.4f}")

# ---------------------------------
# 8. Select best model
# ---------------------------------

best_name = max(
    results,
    key=lambda name: results[name]["macro_f1"]
)

best_model = trained_models[best_name]

print("\nBest Model:", best_name)

# ---------------------------------
# 9. Detailed evaluation
# ---------------------------------

y_pred = best_model.predict(X_test)

report = classification_report(
    y_test,
    y_pred,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

report_df.to_csv(
    "reports/classification_report.csv"
)

# ---------------------------------
# 10. Confusion matrix
# ---------------------------------

labels = sorted(y.unique())

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

plt.figure(figsize=(10, 7))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Cyberbullying Detection - Confusion Matrix")

plt.tight_layout()
plt.savefig("reports/confusion_matrix.png")
plt.close()

# ---------------------------------
# 11. Save model and metrics
# ---------------------------------

joblib.dump(
    best_model,
    "models/best_model.pkl"
)

metrics = {
    "best_model": best_name,
    "model_comparison": results,
    "classes": labels,
    "test_size": 0.20
}

with open("models/metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

print("\nTraining completed!")
print("Best model:", best_name)
print("Model saved successfully!")
print("Reports generated successfully!")
