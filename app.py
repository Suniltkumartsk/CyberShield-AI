
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import re
import sqlite3
import os
import plotly.express as px

from lime.lime_text import LimeTextExplainer

# =========================================
# 1. PAGE CONFIGURATION
# =========================================

st.set_page_config(
    page_title="CyberShield",
    page_icon="🛡️",
    layout="wide"
)

# =========================================
# 2. CUSTOM CSS
# =========================================

st.markdown("""
<style>
.main {
    background-color: #F8FAFC;
}

.block-container {
    padding-top: 2rem;
}

h1, h2, h3 {
    color: #0F172A;
}

[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #E2E8F0;
}

</style>
""", unsafe_allow_html=True)

# =========================================
# 3. LOAD MODEL
# =========================================

@st.cache_resource
def load_model():

    model = joblib.load("models/best_model.pkl")

    with open("models/metrics.json", "r") as f:
        metrics = json.load(f)

    return model, metrics


if not os.path.exists("models/best_model.pkl"):

    st.error("Model not found. Please run python train.py first.")
    st.stop()

model, metrics = load_model()

classes = model.classes_

# =========================================
# 4. TEXT CLEANING
# =========================================

def clean_text(text):

    text = str(text).lower()

    text = re.sub(
        r"http\S+|www\S+",
        " URL ",
        text
    )

    text = re.sub(
        r"@\w+",
        " USER ",
        text
    )

    text = re.sub(
        r"#(\w+)",
        r"\1",
        text
    )

    text = re.sub(
        r"(.)\1{2,}",
        r"\1\1",
        text
    )

    text = re.sub(
        r"[^a-z0-9\s']",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# =========================================
# 5. DATABASE
# =========================================

os.makedirs("database", exist_ok=True)

def initialize_database():

    conn = sqlite3.connect("database/history.db")

    conn.execute("""
        CREATE TABLE IF NOT EXISTS history (

            id INTEGER PRIMARY KEY AUTOINCREMENT,
            input_text TEXT,
            prediction TEXT,
            probability REAL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP

        )
    """)

    conn.commit()
    conn.close()


def save_history(text, prediction, probability):

    conn = sqlite3.connect("database/history.db")

    conn.execute("""
        INSERT INTO history
        (input_text, prediction, probability)
        VALUES (?, ?, ?)
    """, (text, prediction, probability))

    conn.commit()
    conn.close()


def get_history():

    conn = sqlite3.connect("database/history.db")

    df = pd.read_sql_query(
        "SELECT * FROM history ORDER BY id DESC",
        conn
    )

    conn.close()

    return df


initialize_database()

# =========================================
# 6. PREDICTION FUNCTION
# =========================================

def predict_text(text):

    cleaned = clean_text(text)

    if not cleaned:
        return None, None

    probabilities = model.predict_proba([cleaned])[0]

    index = np.argmax(probabilities)

    prediction = classes[index]

    confidence = float(probabilities[index])

    return prediction, probabilities


# =========================================
# 7. SIDEBAR
# =========================================

st.sidebar.title("🛡️ CyberShield")

st.sidebar.caption(
    "AI-Powered Cyberbullying Detection"
)

page = st.sidebar.radio(

    "Navigation",

    [
        "Dashboard",
        "Live Detection",
        "Explainable AI",
        "Batch Detection",
        "Detection History"
    ]

)

st.sidebar.divider()

st.sidebar.info(
    f"Model: {metrics['best_model']}"
)

# =========================================
# 8. DASHBOARD
# =========================================

if page == "Dashboard":

    st.title("🛡️ CyberShield Dashboard")

    st.write(
        "Monitor model performance and detection activity."
    )

    comparison = metrics["model_comparison"]

    best = metrics["best_model"]

    history = get_history()

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Best Model",
        best
    )

    c2.metric(
        "Macro F1 Score",
        f"{comparison[best]['macro_f1']:.2%}"
    )

    c3.metric(
        "Total Predictions",
        len(history)
    )

    st.divider()

    st.subheader("Model Comparison")

    comparison_df = pd.DataFrame(
        comparison
    ).T.reset_index()

    comparison_df = comparison_df.rename(
        columns={"index": "Model"}
    )

    st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True
    )

    fig = px.bar(

        comparison_df,

        x="Model",

        y=["accuracy", "precision", "recall", "macro_f1"],

        barmode="group",

        title="Performance Comparison",

        labels={"value": "Score", "variable": "Metric"}

    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    if not history.empty:

        st.subheader("Prediction Distribution")

        category_counts = (
            history["prediction"]
            .value_counts()
            .reset_index()
        )

        category_counts.columns = [
            "Category",
            "Count"
        ]

        fig = px.pie(
            category_counts,
            names="Category",
            values="Count",
            hole=0.4
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

# =========================================
# 9. LIVE DETECTION
# =========================================

elif page == "Live Detection":

    st.title("🔍 Cyberbullying Detection")

    st.write(
        "Enter a message to identify its predicted category."
    )

    user_text = st.text_area(
        "Enter text",
        placeholder="Type your message here...",
        height=150
    )

    if st.button("Analyze Text", type="primary"):

        if not user_text.strip():

            st.warning("Please enter some text.")

        else:

            prediction, probabilities = predict_text(
                user_text
            )

            confidence = float(np.max(probabilities))

            st.subheader("Analysis Result")

            if prediction.lower() in [
                "not_cyberbullying",
                "not cyberbullying"
            ]:

                st.success(
                    f"Predicted Category: {prediction}"
                )

            else:

                st.warning(
                    f"Predicted Category: {prediction}"
                )

            st.metric(
                "Top Class Probability",
                f"{confidence:.2%}"
            )

            probability_df = pd.DataFrame({

                "Category": classes,

                "Probability": probabilities

            }).sort_values(
                "Probability",
                ascending=False
            )

            st.subheader("Category Probabilities")

            st.dataframe(
                probability_df,
                use_container_width=True,
                hide_index=True
            )

            fig = px.bar(
                probability_df,
                x="Category",
                y="Probability",
                color="Category",
                title="Prediction Probability"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            save_history(
                user_text,
                prediction,
                confidence
            )

# =========================================
# 10. EXPLAINABLE AI
# =========================================

elif page == "Explainable AI":

    st.title("🧠 Explainable AI")

    st.write(
        "Understand which words influenced the prediction."
    )

    explain_text = st.text_area(
        "Enter text for explanation",
        height=130
    )

    if st.button("Explain Prediction", type="primary"):

        if not explain_text.strip():

            st.warning("Enter text first.")

        else:

            cleaned = clean_text(explain_text)

            explainer = LimeTextExplainer(
                class_names=list(classes)
            )

            with st.spinner("Generating explanation..."):

                explanation = explainer.explain_instance(

                    cleaned,

                    classifier_fn=lambda texts: model.predict_proba(
                        [clean_text(t) for t in texts]
                    ),

                    num_features=10,

                    num_samples=1000

                )

            prediction, probabilities = predict_text(
                explain_text
            )

            st.subheader("Prediction")

            st.write(f"Category: **{prediction}**")

            st.write(
                f"Top probability: {np.max(probabilities):.2%}"
            )

            st.subheader("Word Importance")

            explanation_data = explanation.as_list(
                label=int(np.argmax(probabilities))
            )

            explanation_df = pd.DataFrame(
                explanation_data,
                columns=["Word", "Contribution"]
            )

            st.dataframe(
                explanation_df,
                use_container_width=True,
                hide_index=True
            )

            fig = px.bar(

                explanation_df,

                x="Contribution",

                y="Word",

                orientation="h",

                title="LIME Explanation",

                color="Contribution",

                color_continuous_scale="RdYlGn"

            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.caption(
                "LIME shows local feature contributions, not proof that a word is inherently harmful."
            )

# =========================================
# 11. BATCH DETECTION
# =========================================

elif page == "Batch Detection":

    st.title("📂 Batch Detection")

    st.write(
        "Upload a CSV containing a tweet_text column."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV",
        type=["csv"]
    )

    if uploaded_file:

        batch_df = pd.read_csv(uploaded_file)

        if "tweet_text" not in batch_df.columns:

            st.error(
                "CSV must contain a tweet_text column."
            )

        else:

            st.write("Uploaded Dataset")

            st.dataframe(
                batch_df.head(),
                use_container_width=True
            )

            if st.button("Run Batch Prediction"):

                texts = batch_df["tweet_text"].fillna("").astype(str)

                cleaned = texts.apply(clean_text)

                predictions = model.predict(cleaned)

                probabilities = model.predict_proba(cleaned)

                batch_df["predicted_category"] = predictions

                batch_df["probability"] = probabilities.max(axis=1)

                st.success("Analysis completed!")

                st.dataframe(
                    batch_df,
                    use_container_width=True
                )

                csv_data = batch_df.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(

                    "Download Results",

                    data=csv_data,

                    file_name="cyberbullying_predictions.csv",

                    mime="text/csv"

                )

                counts = (
                    batch_df["predicted_category"]
                    .value_counts()
                    .reset_index()
                )

                counts.columns = [
                    "Category",
                    "Count"
                ]

                fig = px.bar(
                    counts,
                    x="Category",
                    y="Count",
                    title="Batch Prediction Distribution"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

# =========================================
# 12. DETECTION HISTORY
# =========================================

elif page == "Detection History":

    st.title("📜 Detection History")

    history = get_history()

    if history.empty:

        st.info("No predictions available yet.")

    else:

        st.dataframe(
            history,
            use_container_width=True,
            hide_index=True
        )

        csv_data = history.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(

            "Export History",

            data=csv_data,

            file_name="detection_history.csv",

            mime="text/csv"

        )

        if st.button("Clear History"):

            conn = sqlite3.connect(
                "database/history.db"
            )

            conn.execute("DELETE FROM history")

            conn.commit()
            conn.close()

            st.success("History cleared!")

            st.rerun()

# =========================================
# 13. FOOTER
# =========================================

st.sidebar.divider()

st.sidebar.caption(
    "CyberShield | Machine Learning Project"
)
