# ============================================================
# CyberShield — AI-Powered Cyberbullying Detection
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import re
import sqlite3
import os
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

from lime.lime_text import LimeTextExplainer

# ============================================================
# 1. PAGE CONFIG & THEME
# ============================================================

st.set_page_config(
    page_title="CyberShield — Cyberbullying Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Color palette ──
COLORS = {
    "primary":    "#6366F1",   # indigo-500
    "success":    "#10B981",   # emerald-500
    "warning":    "#F59E0B",   # amber-500
    "danger":     "#EF4444",   # red-500
    "info":       "#3B82F6",   # blue-500
    "bg_card":    "#FFFFFF",
    "bg_page":    "#F8FAFC",
    "text_dark":  "#0F172A",
    "text_muted": "#64748B",
    "border":     "#E2E8F0",
}

CATEGORY_COLORS = {
    "age":                 "#F59E0B",
    "ethnicity":           "#EF4444",
    "gender":              "#EC4899",
    "religion":            "#8B5CF6",
    "other_cyberbullying": "#F97316",
    "not_cyberbullying":   "#10B981",
}

# ── Custom CSS ──
st.markdown("""
<style>
/* ---- Global ---- */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.main {
    background-color: #F8FAFC;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 1200px;
}

/* ---- Hero header ---- */
.hero-container {
    background: linear-gradient(135deg, #6366F1 0%, #8B5CF6 50%, #A855F7 100%);
    padding: 2.5rem 2rem;
    border-radius: 16px;
    margin-bottom: 1.5rem;
    color: white;
    position: relative;
    overflow: hidden;
}

.hero-container::before {
    content: '';
    position: absolute;
    top: -50%;
    right: -20%;
    width: 400px;
    height: 400px;
    background: rgba(255,255,255,0.08);
    border-radius: 50%;
}

.hero-title {
    font-size: 2rem;
    font-weight: 700;
    margin: 0 0 0.3rem 0;
    color: white !important;
}

.hero-subtitle {
    font-size: 1rem;
    opacity: 0.9;
    margin: 0;
    font-weight: 400;
    color: rgba(255,255,255,0.9) !important;
}

/* ---- Metric cards ---- */
.metric-card {
    background: white;
    padding: 1.4rem 1.2rem;
    border-radius: 14px;
    border: 1px solid #E2E8F0;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    text-align: center;
    transition: transform 0.2s, box-shadow 0.2s;
}

.metric-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(0,0,0,0.08);
}

.metric-value {
    font-size: 1.8rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0.3rem 0;
}

.metric-label {
    font-size: 0.82rem;
    font-weight: 500;
    color: #64748B;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

.metric-icon {
    font-size: 1.6rem;
    margin-bottom: 0.2rem;
}

/* ---- Section headers ---- */
.section-header {
    font-size: 1.25rem;
    font-weight: 600;
    color: #0F172A;
    margin: 1.5rem 0 1rem 0;
    padding-bottom: 0.5rem;
    border-bottom: 2px solid #6366F1;
    display: inline-block;
}

/* ---- Result cards ---- */
.result-card {
    padding: 1.5rem;
    border-radius: 14px;
    border: 1px solid #E2E8F0;
    background: white;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    margin-bottom: 1rem;
}

.result-safe {
    border-left: 5px solid #10B981;
}

.result-warning {
    border-left: 5px solid #EF4444;
}

.result-label {
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    margin-bottom: 0.4rem;
}

.result-prediction {
    font-size: 1.5rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0.3rem 0;
}

.result-confidence {
    font-size: 0.9rem;
    color: #64748B;
}

/* ---- Sidebar ---- */
section[data-testid="stSidebar"] {
    background-color: #0F172A;
}

section[data-testid="stSidebar"] * {
    color: #E2E8F0 !important;
}

section[data-testid="stSidebar"] .stRadio label {
    padding: 0.5rem 0.8rem;
    border-radius: 8px;
    transition: background-color 0.2s;
}

section[data-testid="stSidebar"] .stRadio label:hover {
    background-color: rgba(99, 102, 241, 0.15);
}

/* ---- Badges ---- */
.badge {
    display: inline-block;
    padding: 0.25rem 0.65rem;
    border-radius: 9999px;
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

.badge-safe {
    background: #D1FAE5;
    color: #065F46;
}

.badge-danger {
    background: #FEE2E2;
    color: #991B1B;
}

/* ---- Info boxes ---- */
.info-box {
    background: #EEF2FF;
    border: 1px solid #C7D2FE;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    color: #3730A3;
    font-size: 0.9rem;
    margin-bottom: 1rem;
}

/* ---- Progress bars ---- */
.prob-bar-container {
    background: #F1F5F9;
    border-radius: 8px;
    overflow: hidden;
    height: 28px;
    margin-bottom: 0.5rem;
    position: relative;
}

.prob-bar-fill {
    height: 100%;
    border-radius: 8px;
    display: flex;
    align-items: center;
    padding-left: 10px;
    font-size: 0.78rem;
    font-weight: 600;
    color: white;
    transition: width 0.6s ease;
    min-width: fit-content;
}

.prob-bar-label {
    font-size: 0.82rem;
    font-weight: 500;
    color: #334155;
    margin-bottom: 0.2rem;
}

/* ---- Tables ---- */
[data-testid="stDataFrame"] {
    border-radius: 12px;
    overflow: hidden;
}

/* ---- Footer ---- */
.footer {
    text-align: center;
    color: #94A3B8;
    font-size: 0.8rem;
    padding: 2rem 0 1rem 0;
    border-top: 1px solid #E2E8F0;
    margin-top: 2rem;
}

/* Hide default header */
header[data-testid="stHeader"] {
    background: transparent;
}

</style>
""", unsafe_allow_html=True)

# ============================================================
# 2. LOAD MODEL
# ============================================================

@st.cache_resource
def load_model(mtime=None):
    model = joblib.load("models/best_model.pkl")
    with open("models/metrics.json", "r") as f:
        metrics = json.load(f)
    return model, metrics


if not os.path.exists("models/best_model.pkl"):
    st.error("⚠️ Model not found. Run `python train.py` first.")
    st.stop()

_model_mtime = os.path.getmtime("models/best_model.pkl") if os.path.exists("models/best_model.pkl") else None
model, metrics = load_model(_model_mtime)
classes = model.classes_

# ============================================================
# 3. TEXT CLEANING
# ============================================================

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " URL ", text)
    text = re.sub(r"@\w+", " USER ", text)
    text = re.sub(r"#(\w+)", r"\1", text)
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ============================================================
# 4. DATABASE
# ============================================================

os.makedirs("database", exist_ok=True)

def get_connection():
    return sqlite3.connect("database/history.db")

def initialize_database():
    conn = get_connection()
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
    conn = get_connection()
    conn.execute(
        "INSERT INTO history (input_text, prediction, probability) VALUES (?, ?, ?)",
        (text, prediction, probability),
    )
    conn.commit()
    conn.close()

def get_history():
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM history ORDER BY id DESC", conn)
    conn.close()
    return df

initialize_database()

# ============================================================
# 5. PREDICTION WITH GUARDRAILS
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
    cleaned = text.lower().strip()
    return any(re.search(pat, cleaned) for pat in THREAT_PATTERNS)

def is_benign_conversational(text):
    cleaned = text.lower().strip()
    cleaned_no_punct = re.sub(r"[^a-z\s]", " ", cleaned)
    cleaned_no_punct = re.sub(r"\s+", " ", cleaned_no_punct).strip()
    return any(re.search(pat, cleaned_no_punct) for pat in COMMON_BENIGN_PATTERNS)

def predict_text(text):
    cleaned = clean_text(text)
    if not cleaned:
        return None, None

    # Priority Check: Detect explicit violent threats / coercion / harassment
    if is_violent_threat(text):
        probabilities = model.predict_proba([cleaned])[0].copy()
        if "other_cyberbullying" in classes:
            target_idx = list(classes).index("other_cyberbullying")
            probabilities = np.full(len(classes), 0.01)
            probabilities[target_idx] = 0.95
            probabilities = probabilities / probabilities.sum()
            return "other_cyberbullying", probabilities

    probabilities = model.predict_proba([cleaned])[0].copy()
    index = int(np.argmax(probabilities))
    prediction = classes[index]
    confidence = float(probabilities[index])

    # Guardrail 1: Harmless conversational greetings & introductions
    if is_benign_conversational(text):
        if "not_cyberbullying" in classes:
            not_cb_idx = list(classes).index("not_cyberbullying")
            if confidence < 0.85:
                prediction = "not_cyberbullying"
                probabilities[not_cb_idx] = max(probabilities[not_cb_idx], 0.90)
                probabilities = probabilities / probabilities.sum()
                return prediction, probabilities

    # Guardrail 2: Low-confidence "other_cyberbullying" without threat keywords
    if prediction == "other_cyberbullying" and confidence < 0.55:
        if "not_cyberbullying" in classes:
            not_cb_idx = list(classes).index("not_cyberbullying")
            prediction = "not_cyberbullying"
            probabilities[not_cb_idx] = max(probabilities[not_cb_idx], 0.65)
            probabilities = probabilities / probabilities.sum()

    return prediction, probabilities

# ============================================================
# 6. HELPER: render probability bars
# ============================================================

def render_probability_bars(probabilities, classes_list):
    sorted_indices = np.argsort(probabilities)[::-1]
    for idx in sorted_indices:
        cat = classes_list[idx]
        prob = probabilities[idx]
        color = CATEGORY_COLORS.get(cat, "#6366F1")
        pct = prob * 100
        display_name = cat.replace("_", " ").title()
        st.markdown(f"""
        <div class="prob-bar-label">{display_name}</div>
        <div class="prob-bar-container">
            <div class="prob-bar-fill" style="width: {max(pct, 8)}%; background: {color};">
                {pct:.1f}%
            </div>
        </div>
        """, unsafe_allow_html=True)

# ============================================================
# 7. SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown("""
    <div style="text-align: center; padding: 1.2rem 0;">
        <div style="font-size: 2.4rem;">🛡️</div>
        <div style="font-size: 1.3rem; font-weight: 700; color: #A5B4FC !important; margin-top: 0.3rem;">
            CyberShield
        </div>
        <div style="font-size: 0.8rem; color: #94A3B8 !important; margin-top: 0.2rem;">
            AI-Powered Cyberbullying Detection
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    page = st.radio(
        "Navigate",
        [
            "📊  Dashboard",
            "🔍  Live Detection",
            "🧠  Explainable AI",
            "📂  Batch Analysis",
            "📜  History",
        ],
        label_visibility="collapsed",
    )

    st.divider()

    # Sidebar model info
    best_name = metrics["best_model"]
    best_f1 = metrics["model_comparison"][best_name]["macro_f1"]
    st.markdown(f"""
    <div style="background: rgba(99, 102, 241, 0.12); border-radius: 10px; padding: 0.9rem; text-align: center;">
        <div style="font-size: 0.72rem; font-weight: 600; text-transform: uppercase;
                    letter-spacing: 0.5px; color: #A5B4FC !important;">Active Model</div>
        <div style="font-size: 0.95rem; font-weight: 600; color: #E2E8F0 !important; margin-top: 0.3rem;">
            {best_name}
        </div>
        <div style="font-size: 0.8rem; color: #94A3B8 !important; margin-top: 0.2rem;">
            F1 Score: {best_f1:.2%}
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="footer" style="border-top: 1px solid rgba(255,255,255,0.1); margin-top: 1.5rem;">
        Built with Streamlit & Scikit-Learn
    </div>
    """, unsafe_allow_html=True)

# ============================================================
# 8. DASHBOARD
# ============================================================

if page == "📊  Dashboard":

    # ── Hero ──
    st.markdown("""
    <div class="hero-container">
        <div class="hero-title">📊 Dashboard</div>
        <div class="hero-subtitle">Monitor model performance, detection activity, and category distributions at a glance.</div>
    </div>
    """, unsafe_allow_html=True)

    comparison = metrics["model_comparison"]
    best = metrics["best_model"]
    history = get_history()

    # ── Metric cards ──
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon">🏆</div>
            <div class="metric-label">Best Model</div>
            <div class="metric-value" style="font-size: 1.3rem;">{best}</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon">🎯</div>
            <div class="metric-label">Accuracy</div>
            <div class="metric-value">{comparison[best]['accuracy']:.1%}</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon">📏</div>
            <div class="metric-label">Macro F1</div>
            <div class="metric-value">{comparison[best]['macro_f1']:.1%}</div>
        </div>
        """, unsafe_allow_html=True)

    with c4:
        total_preds = len(history)
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon">📝</div>
            <div class="metric-label">Total Predictions</div>
            <div class="metric-value">{total_preds:,}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")

    # ── Model comparison chart ──
    st.markdown('<div class="section-header">📈 Model Comparison</div>', unsafe_allow_html=True)

    comparison_df = pd.DataFrame(comparison).T.reset_index()
    comparison_df = comparison_df.rename(columns={"index": "Model"})

    metric_names = ["accuracy", "precision", "recall", "macro_f1"]
    fig = go.Figure()

    bar_colors = ["#6366F1", "#8B5CF6", "#A855F7", "#C084FC"]
    for i, metric in enumerate(metric_names):
        fig.add_trace(go.Bar(
            name=metric.replace("_", " ").title(),
            x=comparison_df["Model"],
            y=comparison_df[metric],
            marker_color=bar_colors[i],
            text=[f"{v:.1%}" for v in comparison_df[metric]],
            textposition="outside",
            textfont=dict(size=11),
        ))

    fig.update_layout(
        barmode="group",
        plot_bgcolor="white",
        paper_bgcolor="white",
        yaxis=dict(
            tickformat=".0%",
            range=[0, 1.08],
            gridcolor="#F1F5F9",
            title="",
        ),
        xaxis=dict(title=""),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5,
        ),
        margin=dict(t=50, b=30, l=50, r=20),
        height=400,
        font=dict(family="Inter"),
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Prediction history distribution ──
    if not history.empty:
        col_a, col_b = st.columns(2)

        with col_a:
            st.markdown('<div class="section-header">🍩 Prediction Distribution</div>', unsafe_allow_html=True)
            category_counts = history["prediction"].value_counts().reset_index()
            category_counts.columns = ["Category", "Count"]
            colors = [CATEGORY_COLORS.get(c, "#6366F1") for c in category_counts["Category"]]
            fig_pie = px.pie(
                category_counts,
                names="Category",
                values="Count",
                hole=0.45,
                color="Category",
                color_discrete_map=CATEGORY_COLORS,
            )
            fig_pie.update_traces(
                textposition="outside",
                textinfo="label+percent",
                textfont_size=11,
            )
            fig_pie.update_layout(
                showlegend=False,
                margin=dict(t=20, b=20, l=20, r=20),
                height=360,
                paper_bgcolor="white",
                font=dict(family="Inter"),
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with col_b:
            st.markdown('<div class="section-header">📅 Recent Activity</div>', unsafe_allow_html=True)
            recent = history.head(8)[["input_text", "prediction", "probability", "timestamp"]].copy()
            recent["probability"] = recent["probability"].apply(lambda x: f"{x:.1%}")
            recent.columns = ["Text", "Category", "Confidence", "Time"]
            st.dataframe(
                recent,
                use_container_width=True,
                hide_index=True,
                height=340,
            )

# ============================================================
# 9. LIVE DETECTION
# ============================================================

elif page == "🔍  Live Detection":

    st.markdown("""
    <div class="hero-container">
        <div class="hero-title">🔍 Live Detection</div>
        <div class="hero-subtitle">Enter any text to analyze it for cyberbullying. The model classifies the message and shows confidence scores.</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
        💡 <strong>Tip:</strong> Try pasting a tweet, comment, or message below. The model will classify it into one of six categories
        and show you exactly how confident it is in each one.
    </div>
    """, unsafe_allow_html=True)

    user_text = st.text_area(
        "Enter text to analyze",
        placeholder="Type or paste a message here...",
        height=140,
        label_visibility="collapsed",
    )

    col_btn, col_space = st.columns([1, 3])
    with col_btn:
        analyze_clicked = st.button("🔍  Analyze Text", type="primary", use_container_width=True)

    if analyze_clicked:
        if not user_text.strip():
            st.warning("⚠️ Please enter some text to analyze.")
        else:
            with st.spinner("Analyzing..."):
                prediction, probabilities = predict_text(user_text)
                confidence = float(np.max(probabilities))

            is_safe = prediction.lower() in ["not_cyberbullying", "not cyberbullying"]
            display_pred = prediction.replace("_", " ").title()

            # Result card
            card_class = "result-safe" if is_safe else "result-warning"
            badge_class = "badge-safe" if is_safe else "badge-danger"
            badge_text = "SAFE" if is_safe else "FLAGGED"
            icon = "✅" if is_safe else "⚠️"

            st.markdown(f"""
            <div class="result-card {card_class}">
                <div class="result-label" style="color: {'#10B981' if is_safe else '#EF4444'};">
                    {icon} Analysis Result
                    <span class="badge {badge_class}" style="margin-left: 0.5rem;">{badge_text}</span>
                </div>
                <div class="result-prediction">{display_pred}</div>
                <div class="result-confidence">Confidence: {confidence:.1%}</div>
            </div>
            """, unsafe_allow_html=True)

            # Probability breakdown
            st.markdown('<div class="section-header">📊 Category Probabilities</div>', unsafe_allow_html=True)
            render_probability_bars(probabilities, list(classes))

            # Save to history
            save_history(user_text, prediction, confidence)

            st.markdown("")
            st.caption("✅ This prediction has been saved to your detection history.")

# ============================================================
# 10. EXPLAINABLE AI
# ============================================================

elif page == "🧠  Explainable AI":

    st.markdown("""
    <div class="hero-container">
        <div class="hero-title">🧠 Explainable AI</div>
        <div class="hero-subtitle">Understand <em>why</em> the model made its prediction. LIME highlights the words that pushed the decision.</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
        🔬 <strong>How it works:</strong> LIME (Local Interpretable Model-agnostic Explanations) perturbs words in your text
        and observes how predictions change. Green bars mean the word <em>supports</em> the predicted class; red bars mean the word
        <em>opposes</em> it.
    </div>
    """, unsafe_allow_html=True)

    explain_text = st.text_area(
        "Enter text for explanation",
        placeholder="Type a message to explain...",
        height=130,
        label_visibility="collapsed",
    )

    col_btn, _ = st.columns([1, 3])
    with col_btn:
        explain_clicked = st.button("🔬  Explain Prediction", type="primary", use_container_width=True)

    if explain_clicked:
        if not explain_text.strip():
            st.warning("⚠️ Enter text first.")
        else:
            cleaned = clean_text(explain_text)
            prediction, probabilities = predict_text(explain_text)
            target_idx = int(np.argmax(probabilities))
            confidence = float(np.max(probabilities))
            is_safe = prediction.lower() in ["not_cyberbullying", "not cyberbullying"]
            display_pred = prediction.replace("_", " ").title()

            explainer = LimeTextExplainer(class_names=list(classes))

            with st.spinner("⏳ Generating LIME explanation... This may take a few seconds."):
                explanation = explainer.explain_instance(
                    cleaned,
                    classifier_fn=lambda texts: model.predict_proba(
                        [clean_text(t) for t in texts]
                    ),
                    labels=(target_idx,),
                    num_features=10,
                    num_samples=500,
                )

            # Prediction summary
            col_pred, col_conf = st.columns(2)
            with col_pred:
                badge = "badge-safe" if is_safe else "badge-danger"
                st.markdown(f"""
                <div class="metric-card" style="text-align: left;">
                    <div class="metric-label">Predicted Category</div>
                    <div class="metric-value" style="font-size: 1.3rem;">{display_pred}</div>
                    <span class="badge {badge}">{'SAFE' if is_safe else 'FLAGGED'}</span>
                </div>
                """, unsafe_allow_html=True)
            with col_conf:
                st.markdown(f"""
                <div class="metric-card" style="text-align: left;">
                    <div class="metric-label">Confidence Score</div>
                    <div class="metric-value">{confidence:.1%}</div>
                    <div style="font-size: 0.82rem; color: #64748B;">
                        {'High confidence' if confidence > 0.7 else 'Moderate confidence' if confidence > 0.4 else 'Low confidence'}
                    </div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("")

            # LIME chart
            st.markdown('<div class="section-header">🔬 Word Importance</div>', unsafe_allow_html=True)

            explanation_data = explanation.as_list(label=target_idx) if target_idx in explanation.local_exp else []
            if not explanation_data:
                st.info("ℹ️ No specific influential word contributions identified for this input.")
            else:
                explanation_df = pd.DataFrame(explanation_data, columns=["Word", "Contribution"])
                explanation_df = explanation_df.sort_values("Contribution")

                fig = go.Figure()
                fig.add_trace(go.Bar(
                    x=explanation_df["Contribution"],
                    y=explanation_df["Word"],
                    orientation="h",
                    marker_color=[
                        "#10B981" if v > 0 else "#EF4444"
                        for v in explanation_df["Contribution"]
                    ],
                    text=[f"{v:+.4f}" for v in explanation_df["Contribution"]],
                    textposition="outside",
                    textfont=dict(size=11),
                ))
                fig.update_layout(
                    plot_bgcolor="white",
                    paper_bgcolor="white",
                    xaxis=dict(title="Contribution to Prediction", gridcolor="#F1F5F9"),
                    yaxis=dict(title=""),
                    margin=dict(t=20, b=40, l=100, r=60),
                    height=max(350, len(explanation_df) * 40),
                    font=dict(family="Inter"),
                )
                st.plotly_chart(fig, use_container_width=True)

            st.caption(
                "⚠️ LIME shows *local* feature contributions for this specific input — "
                "it does not mean a word is inherently harmful in all contexts."
            )

# ============================================================
# 11. BATCH ANALYSIS
# ============================================================

elif page == "📂  Batch Analysis":

    st.markdown("""
    <div class="hero-container">
        <div class="hero-title">📂 Batch Analysis</div>
        <div class="hero-subtitle">Upload a CSV with a <code style="background:rgba(255,255,255,0.2);padding:2px 6px;border-radius:4px;">tweet_text</code> column to classify hundreds of messages at once.</div>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=["csv"],
        help="The CSV must contain a column named `tweet_text`.",
    )

    if uploaded_file:
        batch_df = pd.read_csv(uploaded_file)

        if "tweet_text" not in batch_df.columns:
            st.error("❌ CSV must contain a `tweet_text` column.")
        else:
            st.markdown(f"""
            <div class="info-box">
                📄 Uploaded <strong>{len(batch_df):,}</strong> rows.
                Preview of the first 5 rows is shown below.
            </div>
            """, unsafe_allow_html=True)

            st.dataframe(batch_df.head(), use_container_width=True, hide_index=True)

            col_btn, _ = st.columns([1, 3])
            with col_btn:
                run_batch = st.button("🚀  Run Batch Prediction", type="primary", use_container_width=True)

            if run_batch:
                progress_bar = st.progress(0, text="Cleaning text...")
                texts = batch_df["tweet_text"].fillna("").astype(str)
                cleaned = texts.apply(clean_text)
                progress_bar.progress(30, text="Running predictions...")

                predictions = model.predict(cleaned)
                probabilities = model.predict_proba(cleaned)
                progress_bar.progress(80, text="Preparing results...")

                batch_df["predicted_category"] = predictions
                batch_df["confidence"] = probabilities.max(axis=1).round(4)
                progress_bar.progress(100, text="Done!")

                st.success(f"✅ Analyzed **{len(batch_df):,}** messages successfully!")

                # Summary metrics
                flagged = (batch_df["predicted_category"] != "not_cyberbullying").sum()
                safe = (batch_df["predicted_category"] == "not_cyberbullying").sum()
                avg_conf = batch_df["confidence"].mean()

                mc1, mc2, mc3 = st.columns(3)
                with mc1:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-icon">⚠️</div>
                        <div class="metric-label">Flagged</div>
                        <div class="metric-value" style="color: #EF4444;">{flagged:,}</div>
                    </div>
                    """, unsafe_allow_html=True)
                with mc2:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-icon">✅</div>
                        <div class="metric-label">Safe</div>
                        <div class="metric-value" style="color: #10B981;">{safe:,}</div>
                    </div>
                    """, unsafe_allow_html=True)
                with mc3:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-icon">📊</div>
                        <div class="metric-label">Avg Confidence</div>
                        <div class="metric-value">{avg_conf:.1%}</div>
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown("")

                # Results table
                st.markdown('<div class="section-header">📋 Full Results</div>', unsafe_allow_html=True)
                st.dataframe(batch_df, use_container_width=True, hide_index=True)

                csv_data = batch_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️  Download Results as CSV",
                    data=csv_data,
                    file_name="cybershield_batch_results.csv",
                    mime="text/csv",
                    type="primary",
                )

                # Distribution chart
                st.markdown('<div class="section-header">📊 Category Distribution</div>', unsafe_allow_html=True)
                counts = batch_df["predicted_category"].value_counts().reset_index()
                counts.columns = ["Category", "Count"]

                fig = px.bar(
                    counts,
                    x="Category",
                    y="Count",
                    color="Category",
                    color_discrete_map=CATEGORY_COLORS,
                    text="Count",
                )
                fig.update_traces(textposition="outside", textfont_size=12)
                fig.update_layout(
                    plot_bgcolor="white",
                    paper_bgcolor="white",
                    showlegend=False,
                    xaxis=dict(title=""),
                    yaxis=dict(title="Count", gridcolor="#F1F5F9"),
                    margin=dict(t=30, b=30),
                    height=400,
                    font=dict(family="Inter"),
                )
                st.plotly_chart(fig, use_container_width=True)

# ============================================================
# 12. HISTORY
# ============================================================

elif page == "📜  History":

    st.markdown("""
    <div class="hero-container">
        <div class="hero-title">📜 Detection History</div>
        <div class="hero-subtitle">Review all past predictions. Export data for reporting or clear the log to start fresh.</div>
    </div>
    """, unsafe_allow_html=True)

    history = get_history()

    if history.empty:
        st.markdown("""
        <div class="info-box" style="text-align: center; padding: 2rem;">
            📭 <strong>No predictions yet.</strong><br>
            Head to <em>Live Detection</em> or <em>Batch Analysis</em> to get started.
        </div>
        """, unsafe_allow_html=True)
    else:
        # Stats row
        total = len(history)
        flagged = (history["prediction"] != "not_cyberbullying").sum()
        safe = total - flagged
        avg_prob = history["probability"].mean()

        mc1, mc2, mc3, mc4 = st.columns(4)
        with mc1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-icon">📝</div>
                <div class="metric-label">Total</div>
                <div class="metric-value">{total:,}</div>
            </div>
            """, unsafe_allow_html=True)
        with mc2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-icon">⚠️</div>
                <div class="metric-label">Flagged</div>
                <div class="metric-value" style="color: #EF4444;">{flagged:,}</div>
            </div>
            """, unsafe_allow_html=True)
        with mc3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-icon">✅</div>
                <div class="metric-label">Safe</div>
                <div class="metric-value" style="color: #10B981;">{safe:,}</div>
            </div>
            """, unsafe_allow_html=True)
        with mc4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-icon">📊</div>
                <div class="metric-label">Avg Confidence</div>
                <div class="metric-value">{avg_prob:.1%}</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("")

        # Filter
        st.markdown('<div class="section-header">🔎 Filter & Search</div>', unsafe_allow_html=True)
        col_filter, col_search = st.columns([1, 2])

        with col_filter:
            categories = ["All"] + sorted(history["prediction"].unique().tolist())
            selected_cat = st.selectbox("Filter by category", categories)

        with col_search:
            search_term = st.text_input("Search text", placeholder="Search predictions...")

        filtered = history.copy()
        if selected_cat != "All":
            filtered = filtered[filtered["prediction"] == selected_cat]
        if search_term:
            filtered = filtered[
                filtered["input_text"].str.contains(search_term, case=False, na=False)
            ]

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True,
            height=400,
        )

        # Action buttons
        col_export, col_clear, _ = st.columns([1, 1, 2])

        with col_export:
            csv_data = filtered.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️  Export CSV",
                data=csv_data,
                file_name="cybershield_history.csv",
                mime="text/csv",
                use_container_width=True,
            )

        with col_clear:
            if st.button("🗑️  Clear History", use_container_width=True, type="secondary"):
                conn = get_connection()
                conn.execute("DELETE FROM history")
                conn.commit()
                conn.close()
                st.success("History cleared!")
                st.rerun()

# ============================================================
# 13. PAGE FOOTER
# ============================================================

st.markdown("""
<div class="footer">
    🛡️ CyberShield &mdash; AI-Powered Cyberbullying Detection &nbsp;|&nbsp; Built with Streamlit, Scikit-Learn & LIME
</div>
""", unsafe_allow_html=True)
