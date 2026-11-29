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
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Color palette: Cyber Defense Dark Edition ──
COLORS = {
    "primary":    "#06B6D4",   # Electric Cyan
    "primary_dark":"#0891B2",
    "accent":     "#3B82F6",   # Cyber Blue
    "success":    "#10B981",   # Emerald Safe
    "warning":    "#F59E0B",   # Amber Warning
    "danger":     "#EF4444",   # Crimson Alert
    "bg_main":    "#0B1120",   # Deep Slate Night
    "bg_card":    "#131E32",   # Dark Slate Navy Card
    "bg_hover":   "#1B2945",   # Card hover
    "text_main":  "#F8FAFC",   # White text
    "text_muted": "#94A3B8",   # Muted grey text
    "border":     "#1E293B",   # Subtle border
    "glow":       "rgba(6, 182, 212, 0.15)",
}

CATEGORY_COLORS = {
    "age":                 "#F59E0B",   # Amber
    "ethnicity":           "#EF4444",   # Crimson
    "gender":              "#EC4899",   # Fuchsia
    "religion":            "#8B5CF6",   # Purple
    "other_cyberbullying": "#F97316",   # Orange
    "not_cyberbullying":   "#10B981",   # Emerald
}

# ── Custom CSS: Cyber Defense Dark ──
st.markdown("""
<style>
/* ---- Global Dark Theme ---- */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Inter', -apple-system, sans-serif;
    background-color: #0B1120 !important;
    color: #F8FAFC !important;
}

.main {
    background-color: #0B1120;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 1240px;
}

/* Headers */
h1, h2, h3, h4, h5, h6, .stMarkdown p {
    color: #F8FAFC;
}

/* ---- Hero header ---- */
.hero-container {
    background: linear-gradient(135deg, #0F172A 0%, #1E293B 50%, #0891B2 100%);
    padding: 2.2rem 2rem;
    border-radius: 16px;
    margin-bottom: 1.5rem;
    border: 1px solid rgba(6, 182, 212, 0.3);
    box-shadow: 0 8px 32px rgba(6, 182, 212, 0.12);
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
    background: radial-gradient(circle, rgba(6, 182, 212, 0.18) 0%, transparent 70%);
    border-radius: 50%;
}

.hero-title {
    font-size: 2rem;
    font-weight: 800;
    margin: 0 0 0.4rem 0;
    color: #F8FAFC !important;
    letter-spacing: -0.5px;
}

.hero-subtitle {
    font-size: 0.95rem;
    color: #94A3B8 !important;
    margin: 0;
    font-weight: 400;
}

/* ---- Metric cards ---- */
.metric-card {
    background: #131E32;
    padding: 1.3rem 1.1rem;
    border-radius: 14px;
    border: 1px solid #1E293B;
    box-shadow: 0 4px 16px rgba(0,0,0,0.3);
    text-align: center;
    transition: all 0.25s ease;
}

.metric-card:hover {
    transform: translateY(-3px);
    border-color: #06B6D4;
    box-shadow: 0 8px 24px rgba(6, 182, 212, 0.2);
}

.metric-value {
    font-size: 1.8rem;
    font-weight: 800;
    color: #38BDF8;
    margin: 0.3rem 0;
    font-family: 'JetBrains Mono', monospace;
}

.metric-label {
    font-size: 0.8rem;
    font-weight: 600;
    color: #94A3B8;
    text-transform: uppercase;
    letter-spacing: 0.8px;
}

.metric-icon {
    font-size: 1.5rem;
    margin-bottom: 0.2rem;
}

/* ---- Section headers ---- */
.section-header {
    font-size: 1.2rem;
    font-weight: 700;
    color: #F8FAFC;
    margin: 1.5rem 0 1rem 0;
    padding-bottom: 0.4rem;
    border-bottom: 2px solid #06B6D4;
    display: inline-block;
    letter-spacing: -0.3px;
}

/* ---- Result cards ---- */
.result-card {
    padding: 1.5rem;
    border-radius: 14px;
    background: #131E32;
    border: 1px solid #1E293B;
    box-shadow: 0 6px 20px rgba(0,0,0,0.3);
    margin-bottom: 1rem;
}

.result-safe {
    border-left: 5px solid #10B981;
    background: linear-gradient(90deg, rgba(16, 185, 129, 0.08) 0%, #131E32 100%);
}

.result-warning {
    border-left: 5px solid #EF4444;
    background: linear-gradient(90deg, rgba(239, 68, 68, 0.08) 0%, #131E32 100%);
}

.result-label {
    font-size: 0.75rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    margin-bottom: 0.4rem;
}

.result-prediction {
    font-size: 1.6rem;
    font-weight: 800;
    color: #F8FAFC;
    margin: 0.3rem 0;
}

.result-confidence {
    font-size: 0.9rem;
    color: #94A3B8;
    font-family: 'JetBrains Mono', monospace;
}

/* ---- Sidebar Dark ---- */
section[data-testid="stSidebar"] {
    background-color: #070D18 !important;
    border-right: 1px solid #1E293B;
}

section[data-testid="stSidebar"] * {
    color: #E2E8F0 !important;
}

section[data-testid="stSidebar"] .stRadio label {
    padding: 0.6rem 0.9rem;
    border-radius: 8px;
    transition: all 0.2s;
}

section[data-testid="stSidebar"] .stRadio label:hover {
    background-color: rgba(6, 182, 212, 0.15) !important;
    color: #38BDF8 !important;
}

/* ---- Badges ---- */
.badge {
    display: inline-block;
    padding: 0.25rem 0.65rem;
    border-radius: 9999px;
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.6px;
}

.badge-safe {
    background: rgba(16, 185, 129, 0.18);
    color: #34D399;
    border: 1px solid rgba(16, 185, 129, 0.4);
}

.badge-danger {
    background: rgba(239, 68, 68, 0.18);
    color: #F87171;
    border: 1px solid rgba(239, 68, 68, 0.4);
}

/* ---- Info boxes ---- */
.info-box {
    background: #0E1E38;
    border: 1px solid #1E3A8A;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    color: #93C5FD;
    font-size: 0.9rem;
    margin-bottom: 1rem;
}

/* ---- Progress bars ---- */
.prob-bar-container {
    background: #0B132B;
    border-radius: 8px;
    overflow: hidden;
    height: 28px;
    margin-bottom: 0.5rem;
    border: 1px solid #1E293B;
}

.prob-bar-fill {
    height: 100%;
    border-radius: 8px;
    display: flex;
    align-items: center;
    padding-left: 10px;
    font-size: 0.78rem;
    font-weight: 700;
    color: white;
    font-family: 'JetBrains Mono', monospace;
    transition: width 0.6s ease;
    min-width: fit-content;
}

.prob-bar-label {
    font-size: 0.82rem;
    font-weight: 600;
    color: #CBD5E1;
    margin-bottom: 0.2rem;
}

/* ---- Tabs styling ---- */
button[data-baseweb="tab"] {
    color: #94A3B8 !important;
    background-color: transparent !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
    padding: 0.6rem 1rem !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: #06B6D4 !important;
    border-bottom-color: #06B6D4 !important;
}

/* ---- Inputs & TextAreas ---- */
div[data-baseweb="textarea"] textarea, div[data-baseweb="input"] input {
    background-color: #131E32 !important;
    color: #F8FAFC !important;
    border: 1px solid #1E293B !important;
    border-radius: 10px !important;
}

div[data-baseweb="textarea"] textarea:focus, div[data-baseweb="input"] input:focus {
    border-color: #06B6D4 !important;
    box-shadow: 0 0 0 1px #06B6D4 !important;
}

/* ---- Buttons ---- */
button[kind="primary"] {
    background: linear-gradient(135deg, #0891B2 0%, #06B6D4 100%) !important;
    color: #0B1120 !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 8px !important;
    box-shadow: 0 4px 14px rgba(6, 182, 212, 0.35) !important;
}

button[kind="secondary"] {
    background-color: #131E32 !important;
    color: #F8FAFC !important;
    border: 1px solid #1E293B !important;
    border-radius: 8px !important;
}

button[kind="secondary"]:hover {
    border-color: #06B6D4 !important;
    color: #06B6D4 !important;
}

/* ---- Tables ---- */
[data-testid="stDataFrame"] {
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid #1E293B;
}

/* ---- Footer ---- */
.footer {
    text-align: center;
    color: #64748B;
    font-size: 0.8rem;
    padding: 2rem 0 1rem 0;
    border-top: 1px solid #1E293B;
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

@st.cache_data
def load_dataset_sample():
    csv_path = "cyber.csv" if os.path.exists("cyber.csv") else "cyberbullying_tweets.csv"
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    return None

@st.cache_resource
def load_model(mtime=None):
    model = joblib.load("models/best_model.pkl")
    with open("models/metrics.json", "r") as f:
        metrics = json.load(f)
    return model, metrics


if not os.path.exists("models/best_model.pkl"):
    st.error("Model not found. Run train.py first.")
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
        <div style="font-size: 2.6rem; filter: drop-shadow(0 0 12px rgba(6, 182, 212, 0.4));"></div>
        <div style="font-size: 1.35rem; font-weight: 800; color: #38BDF8 !important; margin-top: 0.3rem; letter-spacing: -0.5px;">
            CyberShield
        </div>
        <div style="font-size: 0.78rem; color: #94A3B8 !important; margin-top: 0.2rem; font-weight: 500;">
            AI Cyberbullying Defense Hub
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    page = st.radio(
        "Navigate",
        [
            "Dashboard",
            "Live Detection",
            "Explainable AI",
            "Batch Analysis",
            "Detection History",
        ],
        label_visibility="collapsed",
    )

    st.divider()

    # Sidebar model info
    best_name = metrics["best_model"]
    best_f1 = metrics["model_comparison"][best_name]["macro_f1"]
    st.markdown(f"""
    <div style="background: rgba(6, 182, 212, 0.08); border: 1px solid rgba(6, 182, 212, 0.25); border-radius: 12px; padding: 0.9rem; text-align: center;">
        <div style="font-size: 0.72rem; font-weight: 700; text-transform: uppercase;
                    letter-spacing: 0.6px; color: #38BDF8 !important;">Active Defense Model</div>
        <div style="font-size: 0.95rem; font-weight: 700; color: #F8FAFC !important; margin-top: 0.3rem;">
            {best_name}
        </div>
        <div style="font-size: 0.8rem; color: #34D399 !important; margin-top: 0.2rem; font-family: 'JetBrains Mono', monospace;">
            F1 Score: {best_f1:.2%}
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="footer" style="border-top: 1px solid #1E293B; margin-top: 1.5rem; color: #64748B !important;">
        CyberShield &bull; Defense Ops Edition
    </div>
    """, unsafe_allow_html=True)

# ============================================================
# 8. DASHBOARD
# ============================================================

if page == "Dashboard":

    # ── Hero ──
    st.markdown("""
    <div class="hero-container">
        <div class="hero-title">Cyberbullying Analytics & Monitoring Dashboard</div>
        <div class="hero-subtitle">Real-time threat monitoring, multi-model evaluation benchmarks, detection history intelligence, and dataset exploration.</div>
    </div>
    """, unsafe_allow_html=True)

    comparison = metrics["model_comparison"]
    best = metrics["best_model"]
    history = get_history()

    # Calculate real-time stats
    total_preds = len(history)
    flagged_count = 0
    threat_rate = 0.0
    avg_conf = 0.0

    if total_preds > 0:
        flagged_count = len(history[~history["prediction"].str.lower().isin(["not_cyberbullying", "not cyberbullying"])])
        threat_rate = (flagged_count / total_preds) * 100
        avg_conf = history["probability"].mean() * 100

    # ── Top Metric KPI Cards ──
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon" style="font-size:0.75rem; font-weight:700; color:#38BDF8; letter-spacing:1px;">TOP MODEL</div>
            <div class="metric-label">Best Model</div>
            <div class="metric-value" style="font-size: 1.3rem;">{best}</div>
            <div style="font-size: 0.75rem; color: #10B981; margin-top: 4px;">Top Performing Pipeline</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon" style="font-size:0.75rem; font-weight:700; color:#38BDF8; letter-spacing:1px;">ACCURACY</div>
            <div class="metric-label">Validation Accuracy</div>
            <div class="metric-value">{comparison[best]['accuracy']:.1%}</div>
            <div style="font-size: 0.75rem; color: #6366F1; margin-top: 4px;">Macro F1: {comparison[best]['macro_f1']:.1%}</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon" style="font-size:0.75rem; font-weight:700; color:#F59E0B; letter-spacing:1px;">INCIDENTS</div>
            <div class="metric-label">Threat Incident Rate</div>
            <div class="metric-value" style="color: {'#EF4444' if threat_rate > 50 else '#F59E0B' if threat_rate > 20 else '#10B981'};">
                {threat_rate:.1f}%
            </div>
            <div style="font-size: 0.75rem; color: #64748B; margin-top: 4px;">{flagged_count} Flagged of {total_preds} logged</div>
        </div>
        """, unsafe_allow_html=True)

    with c4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon" style="font-size:0.75rem; font-weight:700; color:#38BDF8; letter-spacing:1px;">CONFIDENCE</div>
            <div class="metric-label">Avg Log Confidence</div>
            <div class="metric-value">{avg_conf:.1f}%</div>
            <div style="font-size: 0.75rem; color: #64748B; margin-top: 4px;">Historical Inference Mean</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Interactive Sub-Tabs ──
    dash_tab1, dash_tab2, dash_tab3, dash_tab4 = st.tabs([
        "Overview & Threat Gauge",
        "Benchmark Evaluation",
        "Detection Analytics",
        "Corpus Explorer",
    ])

    # ────────────────────────────────────────────────────────────
    # TAB 1: OVERVIEW & LIVE GAUGE
    # ────────────────────────────────────────────────────────────
    with dash_tab1:
        col_gauge, col_quick = st.columns([1, 1])

        with col_gauge:
            st.markdown('<div class="section-header"> Live Threat Level Gauge</div>', unsafe_allow_html=True)

            gauge_fig = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=threat_rate,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Flagged Toxicity % in History", 'font': {'size': 15, 'family': 'Inter', 'color': '#F8FAFC'}},
                number={'font': {'color': '#38BDF8', 'family': 'JetBrains Mono'}},
                delta={'reference': 50, 'increasing': {'color': "#EF4444"}, 'decreasing': {'color': "#10B981"}},
                gauge={
                    'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "#64748B", 'tickfont': {'color': '#94A3B8'}},
                    'bar': {'color': "#06B6D4", 'thickness': 0.28},
                    'bgcolor': "#0B132B",
                    'borderwidth': 1,
                    'bordercolor': "#1E293B",
                    'steps': [
                        {'range': [0, 25], 'color': 'rgba(16, 185, 129, 0.2)'},
                        {'range': [25, 60], 'color': 'rgba(245, 158, 11, 0.2)'},
                        {'range': [60, 100], 'color': 'rgba(239, 68, 68, 0.2)'}
                    ],
                    'threshold': {
                        'line': {'color': "#EF4444", 'width': 3},
                        'thickness': 0.75,
                        'value': 75
                    }
                }
            ))
            gauge_fig.update_layout(
                height=300,
                margin=dict(t=30, b=10, l=30, r=30),
                paper_bgcolor="#131E32",
                plot_bgcolor="#131E32",
                font=dict(family="Inter", color="#F8FAFC")
            )
            st.plotly_chart(gauge_fig, use_container_width=True)

            status_color = "#10B981" if threat_rate < 30 else "#F59E0B" if threat_rate < 60 else "#EF4444"
            status_text = "LOW RISK ENVIRONMENT" if threat_rate < 30 else "MODERATE TOXICITY OBSERVED" if threat_rate < 60 else "ELEVATED HARASSMENT DETECTED"
            st.markdown(f"""
            <div style="text-align: center; font-weight: 700; color: {status_color}; font-size: 0.9rem; margin-top: -10px;">
                STATUS: {status_text}
            </div>
            """, unsafe_allow_html=True)

        with col_quick:
            st.markdown('<div class="section-header">Quick Test Samples</div>', unsafe_allow_html=True)
            st.caption("Click any preset sentence to test the pipeline right from the dashboard:")

            preset_samples = [
                ("'Hello good morning everyone!'", "Hello good morning everyone! Hope you have a wonderful day."),
                ("'Nobody likes you, leave this team'", "Nobody likes you, leave this team you are completely useless."),
                ("'Can you please review the attached PR?'", "Can you please review the attached pull request when you get some time?"),
                ("'I will hunt and destroy you'", "I will hunt and destroy you if you do not delete that post right now.")
            ]

            selected_quick = None
            for label, sample in preset_samples:
                if st.button(label, key=f"quick_{label[:15]}", use_container_width=True):
                    selected_quick = sample

            quick_input = st.text_input("Or test custom sentence:", value=selected_quick or "", placeholder="Enter quick text to classify...")
            if quick_input:
                pred_label, pred_probs = predict_text(quick_input)
                is_safe_q = pred_label.lower() in ["not_cyberbullying", "not cyberbullying"]
                badge_bg = "rgba(16, 185, 129, 0.2)" if is_safe_q else "rgba(239, 68, 68, 0.2)"
                badge_fg = "#34D399" if is_safe_q else "#F87171"
                st.markdown(f"""
                <div style="background: #131E32; border-radius: 10px; padding: 14px; border: 1px solid #1E293B; margin-top: 10px;">
                    <div style="font-size: 0.8rem; color: #94A3B8;">Classification Result:</div>
                    <span style="background: {badge_bg}; color: {badge_fg}; font-weight: 700; padding: 4px 10px; border-radius: 6px; font-size: 0.85rem; display: inline-block; margin-top: 6px; border: 1px solid {badge_fg}55;">
                        {pred_label.replace('_', ' ').title()} ({np.max(pred_probs):.1%} confidence)
                    </span>
                </div>
                """, unsafe_allow_html=True)

    # ────────────────────────────────────────────────────────────
    # TAB 2: MODEL COMPARISON & RADAR
    # ────────────────────────────────────────────────────────────
    with dash_tab2:
        st.markdown('<div class="section-header">Model Performance Benchmarks</div>', unsafe_allow_html=True)

        col_radar, col_bars = st.columns([1, 1.2])

        comparison_df = pd.DataFrame(comparison).T.reset_index().rename(columns={"index": "Model"})
        metric_keys = ["accuracy", "precision", "recall", "macro_f1"]
        radar_categories = ["Accuracy", "Precision", "Recall", "Macro F1"]

        with col_radar:
            radar_fig = go.Figure()
            radar_colors = ["#06B6D4", "#10B981", "#EC4899", "#F59E0B", "#8B5CF6"]

            for idx, row in comparison_df.iterrows():
                vals = [row[m] for m in metric_keys]
                vals.append(vals[0])  # Close the radar loop
                cat_loop = radar_categories + [radar_categories[0]]

                radar_fig.add_trace(go.Scatterpolar(
                    r=vals,
                    theta=cat_loop,
                    fill='toself',
                    name=row["Model"],
                    line=dict(color=radar_colors[idx % len(radar_colors)], width=2),
                    opacity=0.65
                ))

            radar_fig.update_layout(
                polar=dict(
                    radialaxis=dict(
                        visible=True,
                        range=[0.70, 0.90],
                        tickformat=".0%",
                        gridcolor="#1E293B",
                        linecolor="#1E293B"
                    ),
                    angularaxis=dict(gridcolor="#1E293B", linecolor="#1E293B"),
                    bgcolor="#131E32"
                ),
                showlegend=True,
                legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5, font=dict(color="#F8FAFC")),
                height=380,
                margin=dict(t=20, b=40, l=30, r=30),
                paper_bgcolor="#131E32",
                plot_bgcolor="#131E32",
                font=dict(family="Inter", size=11, color="#F8FAFC")
            )
            st.plotly_chart(radar_fig, use_container_width=True)

        with col_bars:
            metric_choice = st.selectbox(
                "Filter Benchmark Metric",
                ["Macro F1 (Primary)", "Accuracy", "Precision", "Recall"],
                key="bench_metric_select"
            )
            selected_key = "macro_f1" if "Macro" in metric_choice else metric_choice.lower()

            bar_fig = px.bar(
                comparison_df.sort_values(by=selected_key, ascending=True),
                x=selected_key,
                y="Model",
                orientation='h',
                color="Model",
                text=comparison_df[selected_key].apply(lambda x: f"{x:.2%}"),
                color_discrete_sequence=["#06B6D4", "#38BDF8", "#3B82F6", "#10B981", "#8B5CF6"]
            )
            bar_fig.update_layout(
                xaxis=dict(tickformat=".0%", range=[0, 1.0], gridcolor="#1E293B", title=dict(text="Score", font=dict(color="#CBD5E1")), tickfont=dict(color="#94A3B8")),
                yaxis=dict(title="", tickfont=dict(color="#F8FAFC")),
                showlegend=False,
                height=350,
                paper_bgcolor="#131E32",
                plot_bgcolor="#131E32",
                font=dict(family="Inter", color="#F8FAFC")
            )
            st.plotly_chart(bar_fig, use_container_width=True)

        # Full benchmark dataframe
        st.markdown("**Metric Summary Table**")
        styled_df = comparison_df.copy()
        for m in metric_keys:
            styled_df[m] = styled_df[m].apply(lambda x: f"{x:.2%}")
        st.dataframe(styled_df, use_container_width=True, hide_index=True)

    # ────────────────────────────────────────────────────────────
    # TAB 3: DETECTION INTELLIGENCE
    # ────────────────────────────────────────────────────────────
    with dash_tab3:
        if history.empty:
            st.info("No historical predictions logged yet. Run tests in 'Live Detection' or 'Batch Analysis' to populate analytics.")
        else:
            col_d1, col_d2 = st.columns(2)

            with col_d1:
                st.markdown('<div class="section-header">Category Breakdown</div>', unsafe_allow_html=True)
                category_counts = history["prediction"].value_counts().reset_index()
                category_counts.columns = ["Category", "Count"]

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
                    textfont_color="#F8FAFC"
                )
                fig_pie.update_layout(
                    showlegend=False,
                    margin=dict(t=20, b=20, l=20, r=20),
                    height=340,
                    paper_bgcolor="#131E32",
                    font=dict(family="Inter", color="#F8FAFC"),
                )
                st.plotly_chart(fig_pie, use_container_width=True)

            with col_d2:
                st.markdown('<div class="section-header">Confidence Score Distribution</div>', unsafe_allow_html=True)
                fig_hist = px.histogram(
                    history,
                    x="probability",
                    nbins=12,
                    color="prediction",
                    color_discrete_map=CATEGORY_COLORS,
                    labels={"probability": "Model Confidence", "count": "Frequency"}
                )
                fig_hist.update_layout(
                    plot_bgcolor="#131E32",
                    paper_bgcolor="#131E32",
                    xaxis=dict(tickformat=".0%", gridcolor="#1E293B", title=dict(text="Confidence Level", font=dict(color="#CBD5E1")), tickfont=dict(color="#94A3B8")),
                    yaxis=dict(gridcolor="#1E293B", title=dict(text="Predictions Count", font=dict(color="#CBD5E1")), tickfont=dict(color="#94A3B8")),
                    height=340,
                    margin=dict(t=20, b=20, l=20, r=20),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5, font=dict(color="#F8FAFC")),
                    font=dict(family="Inter", size=10, color="#F8FAFC")
                )
                st.plotly_chart(fig_hist, use_container_width=True)

            # Activity feed with interactive filter
            st.markdown('<div class="section-header">Logged Activity Stream</div>', unsafe_allow_html=True)
            filter_cat = st.selectbox(
                "Filter Activity by Prediction Category",
                ["All Categories"] + list(history["prediction"].unique()),
                key="dash_hist_filter"
            )
            filtered_hist = history if filter_cat == "All Categories" else history[history["prediction"] == filter_cat]

            view_df = filtered_hist.head(15)[["id", "input_text", "prediction", "probability", "timestamp"]].copy()
            view_df["probability"] = view_df["probability"].apply(lambda x: f"{x:.1%}")
            view_df.columns = ["ID", "Message Text", "Assigned Class", "Model Confidence", "Logged Timestamp"]
            st.dataframe(view_df, use_container_width=True, hide_index=True)

    # ────────────────────────────────────────────────────────────
    # TAB 4: DATASET EXPLORER
    # ────────────────────────────────────────────────────────────
    with dash_tab4:
        st.markdown('<div class="section-header">Training Corpus Distribution & Sample Explorer</div>', unsafe_allow_html=True)

        dataset_df = load_dataset_sample()
        if dataset_df is not None:
            col_ds1, col_ds2 = st.columns([1, 1.2])

            with col_ds1:
                class_counts = dataset_df["cyberbullying_type"].value_counts().reset_index()
                class_counts.columns = ["Class", "Count"]

                ds_pie = px.bar(
                    class_counts,
                    x="Class",
                    y="Count",
                    color="Class",
                    color_discrete_map=CATEGORY_COLORS,
                    text="Count"
                )
                ds_pie.update_layout(
                    plot_bgcolor="#131E32",
                    paper_bgcolor="#131E32",
                    xaxis=dict(tickfont=dict(color="#CBD5E1")),
                    yaxis=dict(gridcolor="#1E293B", tickfont=dict(color="#94A3B8")),
                    showlegend=False,
                    height=340,
                    margin=dict(t=20, b=20, l=20, r=20),
                    font=dict(family="Inter", color="#F8FAFC")
                )
                st.plotly_chart(ds_pie, use_container_width=True)
                st.caption(f"Corpus size: **{len(dataset_df):,}** balanced annotated samples across 6 classes.")

            with col_ds2:
                st.markdown("**Interactive Dataset Filter**")
                selected_ds_class = st.selectbox(
                    "Filter by Cyberbullying Category:",
                    ["All Categories"] + sorted(list(dataset_df["cyberbullying_type"].unique())),
                    key="ds_filter_class"
                )
                search_term = st.text_input("Search corpus by keyword:", "", placeholder="Type keywords e.g. school, friend...")

                filtered_corpus = dataset_df
                if selected_ds_class != "All Categories":
                    filtered_corpus = filtered_corpus[filtered_corpus["cyberbullying_type"] == selected_ds_class]
                if search_term.strip():
                    filtered_corpus = filtered_corpus[filtered_corpus["tweet_text"].str.contains(search_term, case=False, na=False)]

                st.write(f"Showing **{len(filtered_corpus):,}** matching samples (displaying first 10):")
                st.dataframe(
                    filtered_corpus[["tweet_text", "cyberbullying_type"]].head(10).rename(
                        columns={"tweet_text": "Corpus Text", "cyberbullying_type": "Annotated Label"}
                    ),
                    use_container_width=True,
                    hide_index=True,
                    height=260
                )
        else:
            st.warning("Training dataset cyber.csv not found.")

# ============================================================
# 9. LIVE DETECTION
# ============================================================

elif page == "Live Detection":

    st.markdown("""
    <div class="hero-container">
        <div class="hero-title">Live Text Classification</div>
        <div class="hero-subtitle">Enter any text to analyze it for cyberbullying. The model classifies the message and shows confidence scores.</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
        <strong>Guidance:</strong> Try pasting a tweet, comment, or message below. The model will classify it into one of six categories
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
        analyze_clicked = st.button("Analyze Text", type="primary", use_container_width=True)

    if analyze_clicked:
        if not user_text.strip():
            st.warning("Please enter input text to analyze.")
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
            icon = "STATUS:"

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
            st.markdown('<div class="section-header">Predicted Class Probabilities</div>', unsafe_allow_html=True)
            render_probability_bars(probabilities, list(classes))

            # Save to history
            save_history(user_text, prediction, confidence)

            st.markdown("")
            st.caption("Record saved to persistent detection history.")

# ============================================================
# 10. EXPLAINABLE AI
# ============================================================

elif page == "Explainable AI":

    st.markdown("""
    <div class="hero-container">
        <div class="hero-title">Model Explainability (LIME)</div>
        <div class="hero-subtitle">Understand <em>why</em> the model made its prediction. LIME highlights the words that pushed the decision.</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
        <strong>Methodology:</strong> LIME (Local Interpretable Model-agnostic Explanations) perturbs words in your text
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
        explain_clicked = st.button("Generate Explanation", type="primary", use_container_width=True)

    if explain_clicked:
        if not explain_text.strip():
            st.warning("Please enter input text to explain.")
        else:
            cleaned = clean_text(explain_text)
            prediction, probabilities = predict_text(explain_text)
            target_idx = int(np.argmax(probabilities))
            confidence = float(np.max(probabilities))
            is_safe = prediction.lower() in ["not_cyberbullying", "not cyberbullying"]
            display_pred = prediction.replace("_", " ").title()

            explainer = LimeTextExplainer(class_names=list(classes))

            with st.spinner("Computing LIME feature weights... Please allow a moment."):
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
            st.markdown('<div class="section-header">Feature Contribution Analysis</div>', unsafe_allow_html=True)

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
                "Note: LIME computes local feature contributions for this specific input — "
                "it does not mean a word is inherently harmful in all contexts."
            )

# ============================================================
# 11. BATCH ANALYSIS
# ============================================================

elif page == "Batch Analysis":

    st.markdown("""
    <div class="hero-container">
        <div class="hero-title">Batch Text Classification</div>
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
            st.error("Uploaded CSV must contain a 'tweet_text' column.")
        else:
            st.markdown(f"""
            <div class="info-box">
                Uploaded <strong>{len(batch_df):,}</strong> rows.
                Preview of the first 5 rows is shown below.
            </div>
            """, unsafe_allow_html=True)

            st.dataframe(batch_df.head(), use_container_width=True, hide_index=True)

            col_btn, _ = st.columns([1, 3])
            with col_btn:
                run_batch = st.button("Run Batch Classification", type="primary", use_container_width=True)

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

                st.success(f"Completed analysis of **{len(batch_df):,}** messages successfully!")

                # Summary metrics
                flagged = (batch_df["predicted_category"] != "not_cyberbullying").sum()
                safe = (batch_df["predicted_category"] == "not_cyberbullying").sum()
                avg_conf = batch_df["confidence"].mean()

                mc1, mc2, mc3 = st.columns(3)
                with mc1:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-icon" style="font-size:0.75rem; font-weight:700; color:#EF4444; letter-spacing:1px;">FLAGGED</div>
                        <div class="metric-label">Flagged</div>
                        <div class="metric-value" style="color: #EF4444;">{flagged:,}</div>
                    </div>
                    """, unsafe_allow_html=True)
                with mc2:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-icon" style="font-size:0.75rem; font-weight:700; color:#10B981; letter-spacing:1px;">CLEAN</div>
                        <div class="metric-label">Safe</div>
                        <div class="metric-value" style="color: #10B981;">{safe:,}</div>
                    </div>
                    """, unsafe_allow_html=True)
                with mc3:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-icon" style="font-size:0.75rem; font-weight:700; color:#38BDF8; letter-spacing:1px;">CONFIDENCE</div>
                        <div class="metric-label">Avg Confidence</div>
                        <div class="metric-value">{avg_conf:.1%}</div>
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown("")

                # Results table
                st.markdown('<div class="section-header">Batch Classification Results</div>', unsafe_allow_html=True)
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
                st.markdown('<div class="section-header"> Category Distribution</div>', unsafe_allow_html=True)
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

elif page == "Detection History":

    st.markdown("""
    <div class="hero-container">
        <div class="hero-title">Classification History</div>
        <div class="hero-subtitle">Review all past predictions. Export data for reporting or clear the log to start fresh.</div>
    </div>
    """, unsafe_allow_html=True)

    history = get_history()

    if history.empty:
        st.markdown("""
        <div class="info-box" style="text-align: center; padding: 2rem;">
            <strong>No prediction records found.</strong><br>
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
                <div class="metric-icon" style="font-size:0.75rem; font-weight:700; color:#38BDF8; letter-spacing:1px;">TOTAL LOGS</div>
                <div class="metric-label">Total</div>
                <div class="metric-value">{total:,}</div>
            </div>
            """, unsafe_allow_html=True)
        with mc2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-icon" style="font-size:0.75rem; font-weight:700; color:#EF4444; letter-spacing:1px;">FLAGGED</div>
                <div class="metric-label">Flagged</div>
                <div class="metric-value" style="color: #EF4444;">{flagged:,}</div>
            </div>
            """, unsafe_allow_html=True)
        with mc3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-icon" style="font-size:0.75rem; font-weight:700; color:#10B981; letter-spacing:1px;">CLEAN</div>
                <div class="metric-label">Safe</div>
                <div class="metric-value" style="color: #10B981;">{safe:,}</div>
            </div>
            """, unsafe_allow_html=True)
        with mc4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-icon" style="font-size:0.75rem; font-weight:700; color:#38BDF8; letter-spacing:1px;">CONFIDENCE</div>
                <div class="metric-label">Avg Confidence</div>
                <div class="metric-value">{avg_prob:.1%}</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("")

        # Filter
        st.markdown('<div class="section-header">Search & Filter Logs</div>', unsafe_allow_html=True)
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
                "Export Data as CSV",
                data=csv_data,
                file_name="cybershield_history.csv",
                mime="text/csv",
                use_container_width=True,
            )

        with col_clear:
            if st.button("Clear History Records", use_container_width=True, type="secondary"):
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
     CyberShield &mdash; AI-Powered Cyberbullying Detection &nbsp;|&nbsp; Built with Streamlit, Scikit-Learn & LIME
</div>
""", unsafe_allow_html=True)
