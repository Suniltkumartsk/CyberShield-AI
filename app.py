# ============================================================
# CyberShield — AI-Powered Cyberbullying Detection
# Run with:  streamlit run app.py
# Needs:     models/best_model.pkl, models/metrics.json
#            .streamlit/config.toml (dark theme, see below)
# ============================================================

import json
import os
import re
import sqlite3

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from lime.lime_text import LimeTextExplainer

st.set_page_config(
    page_title="CyberShield",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# 1. CONSTANTS & STYLE
# ============================================================

SAFE = "not_cyberbullying"

CATEGORY_COLORS = {
    "age": "#F59E0B",
    "ethnicity": "#EF4444",
    "gender": "#EC4899",
    "religion": "#8B5CF6",
    "other_cyberbullying": "#F97316",
    "not_cyberbullying": "#10B981",
}

CATEGORY_LABELS = {
    "age": "Age",
    "ethnicity": "Ethnicity",
    "gender": "Gender",
    "religion": "Religion",
    "other_cyberbullying": "Other cyberbullying",
    "not_cyberbullying": "Not cyberbullying",
}

EXAMPLES = {
    "Friendly": "Good morning everyone! Hope you all have a wonderful day.",
    "Insult": "Nobody likes you, you are completely useless and everyone knows it.",
    "Work message": "Can you please review the attached pull request when you get time?",
    "Threat": "I will hunt and destroy you if you do not delete that post right now.",
}

RULE_NOTES = {
    "threat": "A safety rule detected explicit threat language and overrode the model.",
    "greeting": "A safety rule detected a harmless greeting and overrode a low-confidence model result.",
    "low_confidence": "The model was unsure about 'other cyberbullying', so the result was set to not cyberbullying.",
}


def pretty(category):
    return CATEGORY_LABELS.get(category, str(category).replace("_", " ").title())


st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');

html, body, .stApp {
    font-family: 'Inter', -apple-system, sans-serif;
    background-color: #0B1120;
    color: #F8FAFC;
}
.block-container { padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1240px; }
h1 { font-weight: 700; letter-spacing: -0.5px; }
h2, h3 { font-weight: 600; letter-spacing: -0.2px; }

/* Hero banner */
.hero-banner {
    background: linear-gradient(135deg, #0F172A 0%, #16233B 55%, rgba(6, 182, 212, 0.20) 100%);
    border: 1px solid rgba(34, 211, 238, 0.25);
    border-radius: 16px;
    padding: 1.75rem 2rem;
    margin-bottom: 1.4rem;
    position: relative;
    overflow: hidden;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
}
.hero-banner::after {
    content: "";
    position: absolute;
    top: -60px;
    right: -40px;
    width: 240px;
    height: 240px;
    background: radial-gradient(circle, rgba(34, 211, 238, 0.16) 0%, transparent 70%);
    pointer-events: none;
}
.hero-pill {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.8px;
    text-transform: uppercase;
    color: #22D3EE;
    background: rgba(34, 211, 238, 0.10);
    border: 1px solid rgba(34, 211, 238, 0.28);
    padding: 0.25rem 0.7rem;
    border-radius: 999px;
    margin-bottom: 0.65rem;
}
.hero-title {
    font-size: 1.9rem;
    font-weight: 800;
    color: #F8FAFC;
    margin: 0 0 0.3rem 0;
    letter-spacing: -0.5px;
}
.hero-sub {
    font-size: 0.95rem;
    color: #94A3B8;
    margin: 0;
}

/* Custom KPI cards */
.kpi-card {
    background: linear-gradient(180deg, #131E32 0%, #0F1829 100%);
    border: 1px solid #1E293B;
    border-top: 3px solid var(--kpi-accent, #22D3EE);
    border-radius: 14px;
    padding: 1.15rem 1.25rem;
    height: 100%;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25);
}
.kpi-card:hover {
    transform: translateY(-2px);
    border-color: var(--kpi-accent, #22D3EE);
    box-shadow: 0 8px 24px rgba(6, 182, 212, 0.12);
}
.kpi-label {
    font-size: 0.76rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.7px;
    color: #94A3B8;
    margin-bottom: 0.45rem;
}
.kpi-value {
    font-size: var(--kpi-size, 1.85rem);
    font-weight: 700;
    color: #F8FAFC;
    font-family: 'JetBrains Mono', monospace;
    line-height: 1.2;
    word-break: break-word;
}
.kpi-sub {
    font-size: 0.78rem;
    color: var(--kpi-accent, #94A3B8);
    margin-top: 0.45rem;
    font-weight: 500;
}

/* Bordered panel containers */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: #111A2E;
    border: 1px solid #1E293B !important;
    border-radius: 14px !important;
    padding: 0.35rem 0.25rem;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.22);
}

/* Native metric cards (used on other pages) */
[data-testid="stMetric"] {
    background: #131E32;
    border: 1px solid #1E293B;
    border-radius: 12px;
    padding: 14px 18px;
}
[data-testid="stMetricLabel"] p { color: #94A3B8; font-size: 0.85rem; }
[data-testid="stMetricValue"] > div {
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
    font-size: 1.55rem !important;
}

/* Result card */
.verdict {
    background: #131E32;
    border: 1px solid #1E293B;
    border-left: 6px solid var(--accent);
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin: 0.5rem 0 1rem 0;
}
.verdict .status { font-size: 0.85rem; font-weight: 600; color: var(--accent); }
.verdict .name { font-size: 1.8rem; font-weight: 700; margin: 0.15rem 0; }
.verdict .meta { font-size: 0.9rem; color: #94A3B8; }

/* Quick check inline badge */
.quick-verdict {
    background: #0B1120;
    border: 1px solid #1E293B;
    border-left: 4px solid var(--accent);
    border-radius: 10px;
    padding: 0.85rem 1rem;
    margin-top: 0.65rem;
}
.quick-verdict .qv-title { font-size: 1.05rem; font-weight: 700; color: #F8FAFC; }
.quick-verdict .qv-meta { font-size: 0.82rem; color: #94A3B8; margin-top: 0.15rem; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #070D18;
    border-right: 1px solid #1E293B;
}
.brand { font-size: 1.5rem; font-weight: 800; color: #22D3EE; letter-spacing: -0.4px; }
.brand-sub { font-size: 0.82rem; color: #94A3B8; margin-bottom: 0.5rem; }
.sidebar-card {
    background: rgba(34, 211, 238, 0.06);
    border: 1px solid rgba(34, 211, 238, 0.20);
    border-radius: 12px;
    padding: 0.85rem 1rem;
}
.sidebar-card-label {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.7px;
    color: #22D3EE;
}
.sidebar-card-name { font-size: 0.98rem; font-weight: 700; color: #F8FAFC; margin: 0.25rem 0; }
.sidebar-card-meta { font-size: 0.8rem; color: #34D399; font-family: 'JetBrains Mono', monospace; }

header[data-testid="stHeader"] { background: transparent; }
</style>
""",
    unsafe_allow_html=True,
)


def style_fig(fig, height=340):
    """Transparent background + dark template so charts match the app theme."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(t=30, b=20, l=10, r=10),
        font=dict(family="Inter"),
    )
    return fig


def page_header(title, subtitle):
    st.title(title)
    st.caption(subtitle)


# ============================================================
# 2. MODEL & DATA LOADING
# ============================================================

MODEL_PATH = "models/best_model.pkl"


@st.cache_resource
def load_model(mtime=None):
    model = joblib.load(MODEL_PATH)
    with open("models/metrics.json", "r") as f:
        metrics = json.load(f)
    return model, metrics


@st.cache_data
def load_dataset():
    for path in ("cyber.csv", "cyberbullying_tweets.csv"):
        if os.path.exists(path):
            return pd.read_csv(path)
    return None


if not os.path.exists(MODEL_PATH):
    st.error("Model not found. Run `train.py` first to create `models/best_model.pkl`.")
    st.stop()

model, metrics = load_model(os.path.getmtime(MODEL_PATH))
class_list = list(model.classes_)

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
    return re.sub(r"\s+", " ", text).strip()


# ============================================================
# 4. DATABASE
# ============================================================

os.makedirs("database", exist_ok=True)


def get_connection():
    return sqlite3.connect("database/history.db")


def initialize_database():
    conn = get_connection()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            input_text TEXT,
            prediction TEXT,
            probability REAL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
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
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def clear_history():
    conn = get_connection()
    conn.execute("DELETE FROM history")
    conn.commit()
    conn.close()


initialize_database()

# ============================================================
# 5. PREDICTION WITH SAFETY RULES
# ============================================================

BENIGN_PATTERNS = [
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
    t = text.lower().strip()
    return any(re.search(p, t) for p in THREAT_PATTERNS)


def is_benign_conversational(text):
    t = re.sub(r"[^a-z\s]", " ", text.lower())
    t = re.sub(r"\s+", " ", t).strip()
    return any(re.search(p, t) for p in BENIGN_PATTERNS)


def adjust_probabilities(raw_text, probs):
    """Apply the safety rules. Returns (probabilities, rule_name_or_None)."""
    probs = probs.copy()
    other = class_list.index("other_cyberbullying") if "other_cyberbullying" in class_list else None
    safe = class_list.index(SAFE) if SAFE in class_list else None
    top = int(np.argmax(probs))

    if other is not None and is_violent_threat(raw_text):
        p = np.full(len(probs), 0.01)
        p[other] = 0.95
        return p / p.sum(), "threat"

    if safe is not None and is_benign_conversational(raw_text) and probs[top] < 0.85:
        probs[safe] = max(probs[safe], 0.90)
        return probs / probs.sum(), "greeting"

    if safe is not None and other is not None and top == other and probs[top] < 0.55:
        probs[safe] = max(probs[safe], 0.65)
        return probs / probs.sum(), "low_confidence"

    return probs, None


def predict_many(texts):
    """Predict a list of texts with the same rules used for single messages.

    Returns labels, confidences, rules, probabilities (rows with no readable
    text get label None).
    """
    texts = [str(t) if pd.notna(t) else "" for t in texts]
    cleaned = [clean_text(t) for t in texts]
    valid = [i for i, c in enumerate(cleaned) if c]

    labels = [None] * len(texts)
    confs = [np.nan] * len(texts)
    rules = [None] * len(texts)
    probs = np.full((len(texts), len(class_list)), np.nan)

    if valid:
        raw = model.predict_proba([cleaned[i] for i in valid])
        for i, p in zip(valid, raw):
            p, rule = adjust_probabilities(texts[i], p)
            probs[i] = p
            labels[i] = class_list[int(np.argmax(p))]
            confs[i] = float(p.max())
            rules[i] = rule
    return labels, confs, rules, probs


def confidence_band(conf):
    return "High" if conf >= 0.8 else "Medium" if conf >= 0.55 else "Low"


# ============================================================
# 6. REUSABLE UI PIECES
# ============================================================


def verdict_card(label, conf):
    is_safe = label == SAFE
    accent = "#10B981" if is_safe else "#EF4444"
    status = "No cyberbullying detected" if is_safe else "Cyberbullying detected"
    st.markdown(
        f"""
        <div class="verdict" style="--accent: {accent};">
            <div class="status">{status}</div>
            <div class="name">{pretty(label)}</div>
            <div class="meta">Confidence {conf:.1%} ({confidence_band(conf).lower()})</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def probability_chart(probs):
    df = pd.DataFrame({"Category": [pretty(c) for c in class_list], "Probability": probs, "key": class_list})
    df = df.sort_values("Probability")
    fig = px.bar(
        df,
        x="Probability",
        y="Category",
        orientation="h",
        color="key",
        color_discrete_map=CATEGORY_COLORS,
        text=df["Probability"].apply(lambda v: f"{v:.1%}"),
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(showlegend=False, xaxis=dict(tickformat=".0%", range=[0, 1.1], title=""), yaxis=dict(title=""))
    return style_fig(fig, height=300)


def lime_chart(df):
    df = df.sort_values("Contribution")
    colors = ["#22D3EE" if v > 0 else "#F59E0B" for v in df["Contribution"]]
    fig = go.Figure(
        go.Bar(
            x=df["Contribution"],
            y=df["Word"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.3f}" for v in df["Contribution"]],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(xaxis=dict(title="Influence on the predicted category"), yaxis=dict(title=""))
    return style_fig(fig, height=max(300, len(df) * 38))


def go_to(page_name):
    st.session_state.page = page_name


# ============================================================
# 7. SIDEBAR
# ============================================================

PAGES = ["Overview", "Analyze", "Model Performance", "History"]
if "page" not in st.session_state:
    st.session_state.page = "Overview"

with st.sidebar:
    st.markdown('<div class="brand">CyberShield</div><div class="brand-sub">Cyberbullying detection</div>', unsafe_allow_html=True)
    st.radio("Navigate", PAGES, key="page", label_visibility="collapsed")
    st.divider()
    best_name = metrics["best_model"]
    best_acc = metrics["model_comparison"][best_name]["accuracy"]
    best_f1 = metrics["model_comparison"][best_name]["macro_f1"]
    st.markdown(
        f"""
        <div class="sidebar-card">
            <div class="sidebar-card-label">Active Model</div>
            <div class="sidebar-card-name">{best_name}</div>
            <div class="sidebar-card-meta">F1 {best_f1:.1%} &middot; Acc {best_acc:.1%}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

page = st.session_state.page

# ============================================================
# 8. OVERVIEW
# ============================================================

def kpi_card(label, value, sub, accent="#22D3EE", value_size=None):
    size = value_size or ("1.25rem" if len(str(value)) > 10 else "1.85rem")
    st.markdown(
        f"""
        <div class="kpi-card" style="--kpi-accent: {accent}; --kpi-size: {size};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


if page == "Overview":
    history = get_history()
    best_name = metrics["best_model"]
    best_f1 = metrics["model_comparison"][best_name]["macro_f1"]

    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-pill">System Active &middot; {best_name} (Macro F1 {best_f1:.1%})</div>
            <div class="hero-title">CyberShield Overview</div>
            <div class="hero-sub">Real-time monitoring of analyzed messages, toxicity trends, and model confidence.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if history.empty:
        c1, c2 = st.columns([1.3, 1])
        with c1:
            with st.container(border=True):
                st.subheader("Get started")
                st.write("No messages have been logged yet. Analyze a message or upload a CSV to populate live charts and threat metrics.")
                st.button("Go to Analyze", type="primary", on_click=go_to, args=("Analyze",))
        with c2:
            with st.container(border=True):
                st.subheader("Quick check")
                q_text = st.text_input("Test a sentence right here", placeholder="Type a message and press Enter...")
                if q_text.strip():
                    q_labels, q_confs, _, _ = predict_many([q_text])
                    if q_labels[0] is not None:
                        q_safe = q_labels[0] == SAFE
                        q_accent = "#10B981" if q_safe else "#EF4444"
                        st.markdown(
                            f"""
                            <div class="quick-verdict" style="--accent: {q_accent};">
                                <div class="qv-title">{pretty(q_labels[0])}</div>
                                <div class="qv-meta">Confidence {q_confs[0]:.1%} ({confidence_band(q_confs[0]).lower()})</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
    else:
        flagged_mask = history["prediction"] != SAFE
        total = len(history)
        flagged = int(flagged_mask.sum())
        safe_count = total - flagged
        flag_rate = (flagged / total) * 100
        avg_conf = history["probability"].mean()
        high_conf_pct = (history["probability"] >= 0.8).mean()

        rate_accent = "#10B981" if flag_rate < 30 else "#F59E0B" if flag_rate < 60 else "#EF4444"
        rate_note = "Low risk level" if flag_rate < 30 else "Moderate risk level" if flag_rate < 60 else "Elevated risk level"

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            kpi_card("Messages analyzed", f"{total:,}", f"{safe_count:,} safe messages", "#22D3EE")
        with c2:
            kpi_card("Flagged", f"{flagged:,}", "Requires moderation" if flagged else "No threats logged", "#EF4444" if flagged else "#10B981")
        with c3:
            kpi_card("Flag rate", f"{flag_rate:.1f}%", rate_note, rate_accent)
        with c4:
            kpi_card("Avg confidence", f"{avg_conf:.1%}", f"{high_conf_pct:.0%} high-confidence", "#A855F7")

        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

        # Row 2: Threat Gauge | Category Donut | Confidence Bands
        col_g, col_d, col_c = st.columns([1, 1.15, 1])

        with col_g:
            with st.container(border=True):
                st.subheader("Threat level")
                gauge_fig = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=flag_rate,
                        number={"suffix": "%", "font": {"size": 34, "color": "#F8FAFC", "family": "JetBrains Mono"}},
                        gauge={
                            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#475569"},
                            "bar": {"color": rate_accent, "thickness": 0.28},
                            "bgcolor": "#0B1120",
                            "borderwidth": 1,
                            "bordercolor": "#1E293B",
                            "steps": [
                                {"range": [0, 30], "color": "rgba(16, 185, 129, 0.16)"},
                                {"range": [30, 60], "color": "rgba(245, 158, 11, 0.16)"},
                                {"range": [60, 100], "color": "rgba(239, 68, 68, 0.16)"},
                            ],
                            "threshold": {"line": {"color": "#F8FAFC", "width": 2}, "thickness": 0.75, "value": flag_rate},
                        },
                    )
                )
                gauge_fig.update_layout(margin=dict(t=20, b=10, l=20, r=20))
                st.plotly_chart(style_fig(gauge_fig, 270), use_container_width=True)
                st.caption(f"{rate_note} based on {total:,} logged messages.")

        with col_d:
            with st.container(border=True):
                h_l, h_r = st.columns([1.2, 1])
                h_l.subheader("Categories")
                view = h_r.radio("Show", ["All", "Flagged"], horizontal=True, label_visibility="collapsed")
                src = history if view == "All" else history[flagged_mask]
                if src.empty:
                    st.info("Nothing flagged yet.")
                else:
                    counts = src["prediction"].value_counts().reset_index()
                    counts.columns = ["key", "Count"]
                    counts["Category"] = counts["key"].map(pretty)
                    fig = px.pie(counts, names="Category", values="Count", hole=0.62, color="key", color_discrete_map=CATEGORY_COLORS)
                    fig.update_traces(textinfo="percent", hovertemplate="%{label}: %{value} (%{percent})")
                    fig.update_layout(
                        legend=dict(orientation="h", y=-0.12, x=0.5, xanchor="center", font=dict(size=11)),
                        annotations=[dict(text=f"<b>{len(src):,}</b><br><span style='font-size:11px;color:#94A3B8'>msgs</span>", x=0.5, y=0.5, font_size=20, showarrow=False)],
                    )
                    st.plotly_chart(style_fig(fig, 295), use_container_width=True)

        with col_c:
            with st.container(border=True):
                st.subheader("Confidence bands")
                bands = history["probability"].apply(confidence_band)
                band_order = ["High", "Medium", "Low"]
                band_colors = {"High": "#10B981", "Medium": "#F59E0B", "Low": "#EF4444"}
                band_df = bands.value_counts().reindex(band_order, fill_value=0).reset_index()
                band_df.columns = ["Band", "Count"]
                fig_b = px.bar(band_df, x="Band", y="Count", color="Band", color_discrete_map=band_colors, text="Count")
                fig_b.update_traces(textposition="outside", cliponaxis=False)
                fig_b.update_layout(showlegend=False, xaxis=dict(title=""), yaxis=dict(title=""))
                st.plotly_chart(style_fig(fig_b, 270), use_container_width=True)
                st.caption("High >= 80%, Medium 55-80%, Low < 55%.")

        # Row 3: Activity Timeline | Quick Check
        col_t, col_q = st.columns([1.45, 1])

        with col_t:
            with st.container(border=True):
                st.subheader("Activity over time")
                daily = history.assign(Day=history["timestamp"].dt.date).groupby(["Day", "prediction"]).size().reset_index(name="Count")
                daily["Category"] = daily["prediction"].map(pretty)
                fig = px.bar(daily, x="Day", y="Count", color="prediction", color_discrete_map=CATEGORY_COLORS, labels={"prediction": "Category"})
                fig.update_layout(showlegend=False, xaxis=dict(title=""), yaxis=dict(title="Messages"))
                st.plotly_chart(style_fig(fig, 290), use_container_width=True)
                st.caption("Bars are coloured by category. Times are stored in UTC.")

        with col_q:
            with st.container(border=True):
                st.subheader("Quick check")
                st.caption("Test any message without leaving the dashboard.")
                if "ov_quick" not in st.session_state:
                    st.session_state.ov_quick = ""

                q_cols = st.columns(2)
                for idx, (ex_name, ex_val) in enumerate(list(EXAMPLES.items())[:2]):
                    if q_cols[idx].button(ex_name, key=f"ov_ex_{ex_name}", use_container_width=True):
                        st.session_state.ov_quick = ex_val

                q_input = st.text_input("Message", key="ov_quick", placeholder="Type a sentence to classify...", label_visibility="collapsed")
                if q_input.strip():
                    q_labels, q_confs, _, _ = predict_many([q_input])
                    if q_labels[0] is not None:
                        q_safe = q_labels[0] == SAFE
                        q_accent = "#10B981" if q_safe else "#EF4444"
                        q_status = "Safe" if q_safe else "Flagged"
                        st.markdown(
                            f"""
                            <div class="quick-verdict" style="--accent: {q_accent};">
                                <div class="qv-title">{q_status}: {pretty(q_labels[0])}</div>
                                <div class="qv-meta">Confidence {q_confs[0]:.1%} ({confidence_band(q_confs[0]).lower()})</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                st.markdown("<div style='height: 0.4rem;'></div>", unsafe_allow_html=True)
                st.button("Open full Analyzer", on_click=go_to, args=("Analyze",), use_container_width=True)

        # Row 4: Latest Flagged Messages
        with st.container(border=True):
            st.subheader("Latest flagged messages")
            recent = history[flagged_mask].head(8)
            if recent.empty:
                st.success("No flagged messages so far.")
            else:
                table = pd.DataFrame(
                    {
                        "Time (UTC)": recent["timestamp"].dt.strftime("%d %b %Y, %H:%M"),
                        "Message": recent["input_text"],
                        "Category": recent["prediction"].map(pretty),
                        "Confidence": recent["probability"] * 100,
                    }
                )
                st.dataframe(
                    table,
                    hide_index=True,
                    use_container_width=True,
                    column_config={"Confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=100, format="%.0f%%")},
                )

# ============================================================
# 9. ANALYZE (single message + batch)
# ============================================================

elif page == "Analyze":
    page_header("Analyze", "Check one message, or upload a CSV to check many at once.")

    tab_single, tab_batch = st.tabs(["Single message", "Batch (CSV)"])

    # ── Single message ──
    with tab_single:
        if "msg" not in st.session_state:
            st.session_state.msg = ""

        def set_example(text):
            st.session_state.msg = text

        st.text_area(
            "Message",
            key="msg",
            height=130,
            placeholder="Type or paste a message, tweet or comment...",
        )

        st.caption("Try an example")
        ex_cols = st.columns(len(EXAMPLES))
        for col, (name, text) in zip(ex_cols, EXAMPLES.items()):
            col.button(name, key=f"ex_{name}", on_click=set_example, args=(text,), use_container_width=True)

        btn1, btn2, _ = st.columns([1, 1, 3])
        analyze = btn1.button("Analyze", type="primary", use_container_width=True)
        explain = btn2.button("Explain result", use_container_width=True, help="Shows which words influenced the model (LIME).")

        message = st.session_state.msg

        if analyze:
            if not message.strip():
                st.warning("Enter a message first.")
            else:
                with st.spinner("Analyzing..."):
                    labels, confs, rules, probs = predict_many([message])
                if labels[0] is None:
                    st.warning("That message has no readable text. Add some words and try again.")
                else:
                    save_history(message, labels[0], confs[0])
                    st.session_state.result = dict(text=message, label=labels[0], conf=confs[0], rule=rules[0], probs=probs[0])
                    st.session_state.pop("lime", None)

        result = st.session_state.get("result")

        if explain and result and result["text"] == message:
            explainer = LimeTextExplainer(class_names=class_list)
            target = class_list.index(result["label"])
            with st.spinner("Working out which words mattered..."):
                exp = explainer.explain_instance(
                    clean_text(message),
                    classifier_fn=lambda texts: model.predict_proba([clean_text(t) for t in texts]),
                    labels=(target,),
                    num_features=10,
                    num_samples=500,
                )
            st.session_state.lime = dict(text=message, rows=exp.as_list(label=target))
        elif explain:
            st.warning("Click Analyze first, then Explain result.")

        if result:
            st.divider()
            verdict_card(result["label"], result["conf"])
            if result["rule"]:
                st.info(RULE_NOTES[result["rule"]])

            st.subheader("Probability by category")
            st.plotly_chart(probability_chart(result["probs"]), use_container_width=True)

            lime_res = st.session_state.get("lime")
            if lime_res and lime_res["text"] == result["text"]:
                st.subheader("Words that influenced the result")
                if not lime_res["rows"]:
                    st.info("No single word stood out for this message.")
                else:
                    df = pd.DataFrame(lime_res["rows"], columns=["Word", "Contribution"])
                    st.plotly_chart(lime_chart(df), use_container_width=True)
                    st.caption(
                        "Cyan words push towards the predicted category; amber words push away from it. "
                        "This explains the machine-learning model only, not the safety rules, and applies to this message only."
                    )

    # ── Batch ──
    with tab_batch:
        template = pd.DataFrame({"tweet_text": ["Good morning everyone!", "Nobody likes you, just leave."]})
        top_l, top_r = st.columns([3, 1])
        top_l.caption("Upload a CSV that has one column of message text.")
        top_r.download_button("Download template", template.to_csv(index=False).encode("utf-8"), "cybershield_template.csv", "text/csv", use_container_width=True)

        uploaded = st.file_uploader("CSV file", type=["csv"], label_visibility="collapsed")

        if uploaded:
            try:
                batch_df = pd.read_csv(uploaded)
            except Exception as err:
                st.error(f"Could not read that file: {err}")
                st.stop()

            default = batch_df.columns.get_loc("tweet_text") if "tweet_text" in batch_df.columns else 0
            text_col = st.selectbox("Column with the message text", batch_df.columns, index=default)
            st.caption(f"{len(batch_df):,} rows found. First rows:")
            st.dataframe(batch_df.head(5), hide_index=True, use_container_width=True)

            if st.button("Run batch analysis", type="primary"):
                with st.spinner(f"Analyzing {len(batch_df):,} messages..."):
                    labels, confs, rules, _ = predict_many(batch_df[text_col].tolist())
                out = batch_df.copy()
                out["predicted_category"] = labels
                out["confidence"] = np.round(confs, 4)
                out["rule_applied"] = rules
                st.session_state.batch = dict(name=uploaded.name, df=out)

            batch = st.session_state.get("batch")
            if batch and batch["name"] == uploaded.name:
                res = batch["df"]
                readable = res[res["predicted_category"].notna()]
                skipped = len(res) - len(readable)

                st.divider()
                m1, m2, m3, m4 = st.columns(4)
                n_flag = int((readable["predicted_category"] != SAFE).sum())
                m1.metric("Analyzed", f"{len(readable):,}")
                m2.metric("Flagged", f"{n_flag:,}")
                m3.metric("Not cyberbullying", f"{len(readable) - n_flag:,}")
                m4.metric("Average confidence", f"{readable['confidence'].mean():.1%}")
                if skipped:
                    st.caption(f"{skipped} row(s) had no readable text and were skipped.")

                counts = readable["predicted_category"].value_counts().reset_index()
                counts.columns = ["key", "Count"]
                counts["Category"] = counts["key"].map(pretty)
                fig = px.bar(counts, x="Category", y="Count", color="key", color_discrete_map=CATEGORY_COLORS, text="Count")
                fig.update_traces(textposition="outside", cliponaxis=False)
                fig.update_layout(showlegend=False, xaxis=dict(title=""))
                st.plotly_chart(style_fig(fig, 320), use_container_width=True)

                f1, f2 = st.columns([2, 1])
                options = sorted(readable["predicted_category"].unique())
                chosen = f1.multiselect("Show categories", options, default=options, format_func=pretty)
                min_conf = f2.slider("Minimum confidence", 0.0, 1.0, 0.0, 0.05, format="%.2f")

                shown = readable[readable["predicted_category"].isin(chosen) & (readable["confidence"] >= min_conf)]
                st.caption(f"Showing {len(shown):,} of {len(readable):,} rows")
                st.dataframe(
                    shown,
                    hide_index=True,
                    use_container_width=True,
                    height=380,
                    column_config={"confidence": st.column_config.ProgressColumn("confidence", min_value=0, max_value=1, format="%.2f")},
                )
                st.download_button("Download these results (CSV)", shown.to_csv(index=False).encode("utf-8"), "cybershield_batch_results.csv", "text/csv", type="primary")

# ============================================================
# 10. MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":
    page_header("Model Performance", "How the candidate models compare, and what data they were trained on.")

    comparison = metrics["model_comparison"]
    best = metrics["best_model"]
    comp_df = pd.DataFrame(comparison).T.reset_index().rename(columns={"index": "Model"})
    metric_keys = ["accuracy", "precision", "recall", "macro_f1"]
    metric_names = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "macro_f1": "Macro F1"}

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Best model", best, "Selected production pipeline", "#22D3EE", value_size="1.2rem")
    with c2:
        kpi_card("Accuracy", f"{comparison[best]['accuracy']:.1%}", "Test split accuracy", "#10B981")
    with c3:
        kpi_card("Macro F1", f"{comparison[best]['macro_f1']:.1%}", "Balanced across 6 classes", "#A855F7")
    with c4:
        kpi_card("Models compared", len(comp_df), "Trained & evaluated", "#F59E0B")
    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    tab_cmp, tab_data = st.tabs(["Compare models", "Training data"])

    with tab_cmp:
        left, right = st.columns([1, 1.1])

        with left:
            fig = go.Figure()
            palette = ["#22D3EE", "#10B981", "#EC4899", "#F59E0B", "#8B5CF6", "#3B82F6"]
            for i, row in comp_df.iterrows():
                vals = [row[k] for k in metric_keys]
                fig.add_trace(
                    go.Scatterpolar(
                        r=vals + vals[:1],
                        theta=[metric_names[k] for k in metric_keys] + [metric_names[metric_keys[0]]],
                        name=row["Model"],
                        fill="toself",
                        opacity=0.5,
                        line=dict(color=palette[i % len(palette)], width=2),
                    )
                )
            low = max(0.0, np.floor((comp_df[metric_keys].min().min() - 0.05) * 20) / 20)
            fig.update_layout(
                polar=dict(radialaxis=dict(range=[low, 1.0], tickformat=".0%"), bgcolor="rgba(0,0,0,0)"),
                legend=dict(orientation="h", y=-0.15, x=0.5, xanchor="center"),
            )
            st.plotly_chart(style_fig(fig, 400), use_container_width=True)

        with right:
            choice = st.selectbox("Metric", list(metric_names.values()))
            key = next(k for k, v in metric_names.items() if v == choice)
            ordered = comp_df.sort_values(key)
            fig = px.bar(ordered, x=key, y="Model", orientation="h", text=ordered[key].apply(lambda v: f"{v:.2%}"), color_discrete_sequence=["#22D3EE"])
            fig.update_traces(textposition="outside", cliponaxis=False)
            fig.update_layout(xaxis=dict(tickformat=".0%", range=[0, 1.1], title=""), yaxis=dict(title=""))
            st.plotly_chart(style_fig(fig, 320), use_container_width=True)

        table = comp_df.copy()
        for k in metric_keys:
            table[k] = table[k].apply(lambda v: f"{v:.2%}")
        table = table.rename(columns=metric_names)
        st.dataframe(table, hide_index=True, use_container_width=True)

    with tab_data:
        data = load_dataset()
        if data is None:
            st.warning("Training dataset not found. Place `cyber.csv` next to `app.py` to explore it here.")
        else:
            left, right = st.columns([1, 1.2])
            with left:
                counts = data["cyberbullying_type"].value_counts().reset_index()
                counts.columns = ["key", "Count"]
                counts["Class"] = counts["key"].map(pretty)
                fig = px.bar(counts, x="Class", y="Count", color="key", color_discrete_map=CATEGORY_COLORS, text="Count")
                fig.update_traces(textposition="outside", cliponaxis=False)
                fig.update_layout(showlegend=False, xaxis=dict(title=""))
                st.plotly_chart(style_fig(fig, 340), use_container_width=True)
                st.caption(f"{len(data):,} labelled samples across {counts.shape[0]} classes.")

            with right:
                f1, f2 = st.columns(2)
                cls = f1.selectbox("Category", ["All"] + sorted(data["cyberbullying_type"].unique()), format_func=lambda c: c if c == "All" else pretty(c))
                term = f2.text_input("Search text", placeholder="e.g. school")
                view = data
                if cls != "All":
                    view = view[view["cyberbullying_type"] == cls]
                if term.strip():
                    view = view[view["tweet_text"].str.contains(term, case=False, na=False, regex=False)]
                st.caption(f"{len(view):,} matching samples (first 10 shown)")
                st.dataframe(
                    view[["tweet_text", "cyberbullying_type"]].head(10).rename(columns={"tweet_text": "Text", "cyberbullying_type": "Label"}),
                    hide_index=True,
                    use_container_width=True,
                    height=300,
                )

# ============================================================
# 11. HISTORY
# ============================================================

elif page == "History":
    page_header("History", "Every message you have analyzed. Filter, export, or clear the log.")

    history = get_history()

    if history.empty:
        st.info("The log is empty. Analyze a message and it will appear here.")
        st.button("Go to Analyze", type="primary", on_click=go_to, args=("Analyze",))
    else:
        f1, f2, f3 = st.columns([2, 2, 1.5])
        options = sorted(history["prediction"].unique())
        chosen = f1.multiselect("Categories", options, default=options, format_func=pretty)
        term = f2.text_input("Search text", placeholder="Search messages...")
        min_conf = f3.slider("Min confidence", 0.0, 1.0, 0.0, 0.05, format="%.2f")

        filtered = history[history["prediction"].isin(chosen) & (history["probability"] >= min_conf)]
        if term.strip():
            filtered = filtered[filtered["input_text"].str.contains(term, case=False, na=False, regex=False)]

        st.caption(f"Showing {len(filtered):,} of {len(history):,} records")

        table = pd.DataFrame(
            {
                "Time (UTC)": filtered["timestamp"].dt.strftime("%d %b %Y, %H:%M"),
                "Message": filtered["input_text"],
                "Category": filtered["prediction"].map(pretty),
                "Confidence": filtered["probability"] * 100,
            }
        )
        st.dataframe(
            table,
            hide_index=True,
            use_container_width=True,
            height=430,
            column_config={"Confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=100, format="%.0f%%")},
        )

        e1, e2, _ = st.columns([1, 1.4, 2])
        e1.download_button("Export CSV", filtered.to_csv(index=False).encode("utf-8"), "cybershield_history.csv", "text/csv", use_container_width=True)

        with e2.popover("Clear all history", use_container_width=True):
            st.write("This permanently deletes every record in the log.")
            if st.button("Yes, delete everything", type="primary"):
                clear_history()
                st.rerun()

# ============================================================
# 12. FOOTER
# ============================================================

st.divider()
st.caption("CyberShield · Built with Streamlit, scikit-learn and LIME")
