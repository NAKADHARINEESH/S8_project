"""Transformer-Based Multilingual Fake News Detection
and Misinformation Analysis System.

Commercial-grade Streamlit SaaS interface featuring:
- Genuine scrypt-hashed authentication (Login / Signup / Session Expiration / Logout)
- Real multilingual Transformer analysis (mDeBERTa-v3) + independent evidence verification
- Non-sports multilingual Demonstration Library (EN, TA, HI, ES)
- User-isolated History with sequential per-user IDs (1, 2, 3, ...)
- Real-time Analytics Dashboard scoped strictly to the logged-in user

Run with:
    streamlit run app.py
"""

import html
import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import (
    APP_BRAND_NAME,
    APP_TAGLINE,
    CLASS_FAKE,
    CLASS_MISLEADING,
    CLASS_REAL,
    CLASS_UNVERIFIED,
    LANGUAGE_NAMES,
    OFFICIAL_PROJECT_TITLE,
    SESSION_TTL_HOURS,
    VERDICT_FALSE,
    VERDICT_MISLEADING,
    VERDICT_TRUE,
    VERDICT_UNVERIFIED,
)
from modules.auth import (
    authenticate_user,
    logout_session,
    register_user,
    validate_session,
)
from modules.database import (
    delete_prediction,
    get_all_predictions,
    get_statistics,
    init_db,
    parse_sources_json,
    save_feedback,
)
from modules.demo_samples import DEMO_LANGUAGES, DEMO_LIBRARY, DEMO_TOPICS
from modules.pipeline import analyze_news
from modules.predictor import get_predictor

# ---------------------------------------------------------------------------
# Page Setup & Premium AI SaaS Design System
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title=OFFICIAL_PROJECT_TITLE,
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

SAAS_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"], .stApp {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        color: #0F172A;
    }

    .stApp {
        background: #F8FAFC;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }

    /* Subtle entrance animation */
    @keyframes fadeSlideIn {
        from { opacity: 0; transform: translateY(8px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .anim-in {
        animation: fadeSlideIn 0.35s ease-out;
    }

    /* Sidebar dark-slate SaaS styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0F172A 0%, #162036 100%);
        border-right: 1px solid #1E293B;
    }
    [data-testid="stSidebar"] * {
        color: #E2E8F0;
    }
    [data-testid="stSidebar"] hr {
        border-color: rgba(148, 163, 184, 0.2);
    }
    [data-testid="stSidebar"] .stButton > button {
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(148, 163, 184, 0.22);
        color: #F8FAFC !important;
        border-radius: 10px;
        font-weight: 500;
        transition: all 0.18s ease;
    }
    [data-testid="stSidebar"] .stButton > button:hover {
        background: rgba(79, 70, 229, 0.32);
        border-color: #818CF8;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        padding: 0.45rem 0.65rem;
        border-radius: 9px;
        margin-bottom: 0.2rem;
        transition: background 0.15s ease;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: rgba(255, 255, 255, 0.07);
    }

    /* Brand Header inside Sidebar */
    .sb-brand {
        display: flex;
        align-items: center;
        gap: 0.65rem;
        padding: 0.35rem 0.2rem 0.8rem 0.2rem;
    }
    .sb-logo {
        width: 38px;
        height: 38px;
        border-radius: 10px;
        background: linear-gradient(135deg, #4F46E5 0%, #0EA5E9 100%);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.15rem;
        box-shadow: 0 4px 12px rgba(79, 70, 229, 0.4);
        flex-shrink: 0;
    }
    .sb-brand-title {
        font-size: 0.94rem;
        font-weight: 700;
        color: #FFFFFF !important;
        line-height: 1.2;
    }
    .sb-brand-sub {
        font-size: 0.72rem;
        color: #94A3B8 !important;
    }

    /* User profile card in Sidebar */
    .sb-profile {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 12px;
        padding: 0.75rem 0.85rem;
        display: flex;
        align-items: center;
        gap: 0.7rem;
        margin: 0.4rem 0 0.9rem 0;
    }
    .sb-avatar {
        width: 36px;
        height: 36px;
        border-radius: 999px;
        background: linear-gradient(135deg, #6366F1, #14B8A6);
        color: #FFFFFF !important;
        font-weight: 700;
        font-size: 0.86rem;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }
    .sb-name {
        font-size: 0.86rem;
        font-weight: 600;
        color: #F8FAFC !important;
        line-height: 1.2;
    }
    .sb-email {
        font-size: 0.72rem;
        color: #94A3B8 !important;
        word-break: break-all;
    }

    /* Status chip in Sidebar */
    .sb-status {
        background: rgba(15, 23, 42, 0.65);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 10px;
        padding: 0.7rem 0.85rem;
        font-size: 0.76rem;
        line-height: 1.55;
        color: #CBD5E1 !important;
    }
    .dot-green {
        display: inline-block;
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #22C55E;
        margin-right: 5px;
    }

    /* Auth Split Hero */
    .auth-hero {
        background: linear-gradient(145deg, #0F172A 0%, #1E293B 52%, #312E81 100%);
        color: #FFFFFF;
        padding: 2.3rem 2.1rem;
        border-radius: 18px;
        box-shadow: 0 20px 45px rgba(15, 23, 42, 0.18);
        height: 100%;
    }
    .auth-eyebrow {
        display: inline-block;
        background: rgba(129, 140, 248, 0.22);
        border: 1px solid rgba(129, 140, 248, 0.45);
        color: #E0E7FF;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        padding: 0.28rem 0.72rem;
        border-radius: 999px;
        margin-bottom: 1rem;
    }
    .auth-brand {
        font-size: 2rem;
        font-weight: 800;
        line-height: 1.18;
        margin: 0 0 0.65rem 0;
        color: #FFFFFF;
    }
    .auth-official {
        font-size: 0.96rem;
        color: #CBD5E1;
        line-height: 1.55;
        margin-bottom: 1.4rem;
    }
    .auth-feat {
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 12px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.7rem;
    }
    .auth-feat strong {
        color: #FFFFFF;
        font-size: 0.88rem;
        display: block;
    }
    .auth-feat span {
        color: #CBD5E1;
        font-size: 0.8rem;
    }

    /* Executive Page Hero Banner */
    .page-hero {
        background: linear-gradient(120deg, #0F172A 0%, #1E293B 60%, #3730A3 100%);
        color: #FFFFFF;
        padding: 1.55rem 1.85rem;
        border-radius: 16px;
        margin-bottom: 1.35rem;
        box-shadow: 0 12px 30px rgba(15, 23, 42, 0.10);
    }
    .page-hero-eyebrow {
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #A5B4FC;
        margin-bottom: 0.35rem;
    }
    .page-hero h1 {
        margin: 0;
        font-size: 1.62rem;
        font-weight: 800;
        color: #FFFFFF;
        letter-spacing: -0.02em;
    }
    .page-hero p {
        margin: 0.4rem 0 0 0;
        font-size: 0.9rem;
        color: #CBD5E1;
    }

    /* Elevated KPI Cards */
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.05rem 1.15rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        transition: transform 0.16s ease, box-shadow 0.16s ease;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(15, 23, 42, 0.07);
    }
    .kpi-label {
        font-size: 0.75rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .kpi-value {
        font-size: 1.75rem;
        font-weight: 800;
        color: #0F172A;
        margin: 0.25rem 0 0.15rem 0;
        line-height: 1.1;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #64748B;
    }
    .kpi-accent-indigo { border-top: 3px solid #4F46E5; }
    .kpi-accent-green { border-top: 3px solid #16A34A; }
    .kpi-accent-red { border-top: 3px solid #DC2626; }
    .kpi-accent-amber { border-top: 3px solid #D97706; }
    .kpi-accent-slate { border-top: 3px solid #64748B; }

    /* Result Verdicts */
    .verdict-banner {
        padding: 1.25rem 1.5rem;
        border-radius: 14px;
        margin: 0.75rem 0 1rem 0;
        border: 1px solid;
        border-left: 6px solid;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
    }
    .verdict-real {
        background: #F0FDF4;
        border-color: #BBF7D0;
        border-left-color: #16A34A;
        color: #14532D;
    }
    .verdict-fake {
        background: #FEF2F2;
        border-color: #FECACA;
        border-left-color: #DC2626;
        color: #7F1D1D;
    }
    .verdict-misleading {
        background: #FFFBEB;
        border-color: #FDE68A;
        border-left-color: #D97706;
        color: #78350F;
    }
    .verdict-unverified {
        background: #F1F5F9;
        border-color: #CBD5E1;
        border-left-color: #64748B;
        color: #1E293B;
    }
    .verdict-title {
        font-size: 1.32rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.01em;
    }
    .verdict-sub {
        font-size: 0.88rem;
        margin: 0.35rem 0 0 0;
        opacity: 0.9;
    }

    /* Badges & Chips */
    .badge {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
        margin-left: 0.4rem;
        vertical-align: middle;
    }
    .risk-low { background: #DCFCE7; color: #166534; }
    .risk-medium { background: #FEF3C7; color: #92400E; }
    .risk-high { background: #FEE2E2; color: #991B1B; }
    .stance-sup { background: #DCFCE7; color: #166534; }
    .stance-con { background: #FEE2E2; color: #991B1B; }
    .stance-mix { background: #FEF3C7; color: #92400E; }
    .stance-ref { background: #E2E8F0; color: #334155; }

    .keyword-chip {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        border-radius: 7px;
        font-size: 0.8rem;
        margin: 0.18rem 0.3rem 0.18rem 0;
        font-weight: 500;
    }
    .chip-warn { background: #FEF2F2; color: #991B1B; border: 1px solid #FECACA; }
    .chip-good { background: #F0FDF4; color: #166534; border: 1px solid #BBF7D0; }

    /* Evidence & Activity Cards */
    .evidence-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.95rem 1.15rem;
        margin-bottom: 0.65rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    }
    .activity-row {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 11px;
        padding: 0.72rem 0.95rem;
        margin-bottom: 0.5rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0.8rem;
    }
    .activity-text {
        font-size: 0.86rem;
        font-weight: 500;
        color: #0F172A;
    }
    .activity-meta {
        font-size: 0.75rem;
        color: #64748B;
        margin-top: 0.15rem;
    }

    /* Demo sample card */
    .demo-meta {
        font-size: 0.73rem;
        color: #64748B;
        margin-bottom: 0.3rem;
    }
    .demo-title {
        font-size: 0.88rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 0.25rem;
    }

    /* Input & Button Polish */
    .stTextArea textarea, .stTextInput input {
        border-radius: 10px !important;
        border: 1px solid #CBD5E1 !important;
        font-size: 0.95rem !important;
        background: #FFFFFF !important;
    }
    .stTextArea textarea:focus, .stTextInput input:focus {
        border-color: #4F46E5 !important;
        box-shadow: 0 0 0 3px rgba(79, 70, 229, 0.12) !important;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #4F46E5 0%, #4338CA 100%) !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        color: #FFFFFF !important;
        box-shadow: 0 4px 12px rgba(79, 70, 229, 0.25);
        transition: all 0.16s ease;
    }
    .stButton > button[kind="primary"]:hover {
        box-shadow: 0 6px 18px rgba(79, 70, 229, 0.38);
        transform: translateY(-1px);
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #FFFFFF;
        border-color: #E2E8F0 !important;
        border-radius: 14px !important;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
    }
    .footer-note {
        text-align: center;
        font-size: 0.78rem;
        color: #94A3B8;
        margin-top: 2.2rem;
        padding-top: 1rem;
        border-top: 1px solid #E2E8F0;
    }
    @media (max-width: 768px) {
        .block-container { padding: 1rem 0.75rem 2rem 0.75rem; }
        .auth-hero { padding: 1.5rem 1.25rem; }
        .auth-brand { font-size: 1.5rem; }
        .page-hero { padding: 1.15rem 1.15rem; }
        .page-hero h1 { font-size: 1.28rem; }
        .kpi-value { font-size: 1.4rem; }
        .kpi-card { margin-bottom: 0.6rem; }
        .activity-row { flex-direction: column; align-items: flex-start; gap: 0.45rem; }
        .verdict-title { font-size: 1.08rem; }
    }
</style>
"""
st.markdown(SAAS_CSS, unsafe_allow_html=True)

LANGUAGE_OPTIONS = ["Auto-Detect"] + sorted(LANGUAGE_NAMES.values())
CLASS_OPTIONS = ["All", CLASS_REAL, CLASS_FAKE, CLASS_MISLEADING, CLASS_UNVERIFIED]
NAV_PAGES = ["Dashboard", "Analyze & Verify", "History", "About Project"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_cached_predictor():
    """Load the multilingual Transformer once and reuse across requests."""
    return get_predictor()


def _has_fact_check_key() -> bool:
    if os.environ.get("GOOGLE_FACT_CHECK_API_KEY", "").strip():
        return True
    try:
        return bool(str(st.secrets.get("GOOGLE_FACT_CHECK_API_KEY", "")).strip())
    except Exception:
        return False


def _initials(name: str) -> str:
    parts = [p[0].upper() for p in (name or "U").split() if p]
    return "".join(parts[:2]) or "U"


def _classification_style(cls: str) -> tuple:
    """Return (css_class, icon, headline, badge_color_bg, badge_color_fg)."""
    if cls == CLASS_REAL:
        return "verdict-real", "✅", "Real — Supported by Reliable Evidence", "#DCFCE7", "#166534"
    if cls == CLASS_FAKE:
        return "verdict-fake", "❌", "Fake — Contradicted by Reliable Evidence", "#FEE2E2", "#991B1B"
    if cls == CLASS_MISLEADING:
        return "verdict-misleading", "⚠️", "Misleading — Mixed or Conflicting Evidence", "#FEF3C7", "#92400E"
    return "verdict-unverified", "❓", "Unverified — Insufficient Reliable Evidence", "#E2E8F0", "#334155"


def _kpi_card(label: str, value: str, sub: str, accent: str) -> str:
    return (
        f'<div class="kpi-card {accent}">'
        f'<div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="kpi-value">{html.escape(value)}</div>'
        f'<div class="kpi-sub">{html.escape(sub)}</div>'
        f"</div>"
    )


def _pct(part: int, total: int) -> str:
    if total <= 0:
        return "0.0% of total"
    return f"{(part / total) * 100:.1f}% of total"


# Initialize DB schema safely (non-destructive migration preserving existing rows)
init_db()

# Session state defaults
if "auth_token" not in st.session_state:
    st.session_state["auth_token"] = None
if "auth_mode" not in st.session_state:
    st.session_state["auth_mode"] = "login"
if "auth_flash" not in st.session_state:
    st.session_state["auth_flash"] = ""
if "active_page" not in st.session_state:
    st.session_state["active_page"] = "Dashboard"
if "news_input" not in st.session_state:
    st.session_state["news_input"] = ""
if "selected_language" not in st.session_state:
    st.session_state["selected_language"] = "Auto-Detect"
if "last_result" not in st.session_state:
    st.session_state["last_result"] = None
if "feedback_saved_for" not in st.session_state:
    st.session_state["feedback_saved_for"] = set()


def _clear_session_data() -> None:
    st.session_state["auth_token"] = None
    st.session_state["last_result"] = None
    st.session_state["news_input"] = ""
    st.session_state["selected_language"] = "Auto-Detect"
    st.session_state["feedback_saved_for"] = set()
    st.session_state["active_page"] = "Dashboard"
    st.session_state.pop("nav_radio", None)


def _load_demo_sample(sample_lang: str, sample_text: str) -> None:
    st.session_state["selected_language"] = sample_lang
    st.session_state["news_input"] = sample_text
    st.session_state["last_result"] = None
    st.session_state["active_page"] = "Analyze & Verify"
    st.session_state.pop("nav_radio", None)


def _clear_analysis_input() -> None:
    st.session_state["news_input"] = ""
    st.session_state["selected_language"] = "Auto-Detect"
    st.session_state["last_result"] = None


# ---------------------------------------------------------------------------
# Plotly Chart Builders
# ---------------------------------------------------------------------------
def build_probability_chart(real_prob: float, fake_prob: float) -> go.Figure:
    fig = go.Figure(
        go.Bar(
            x=[real_prob, fake_prob],
            y=["Real (Style)", "Fake (Style)"],
            orientation="h",
            marker=dict(color=["#16A34A", "#DC2626"], line=dict(width=0)),
            text=[f"{real_prob:.1f}%", f"{fake_prob:.1f}%"],
            textposition="auto",
        )
    )
    fig.update_layout(
        title=dict(text="AI Linguistic Style Probabilities (Binary)", font=dict(size=14, color="#0F172A")),
        height=230,
        margin=dict(l=12, r=20, t=44, b=20),
        xaxis=dict(range=[0, 100], title="Model Confidence (%)", gridcolor="#F1F5F9"),
        yaxis=dict(title=""),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#334155"),
    )
    return fig


def build_risk_gauge(clickbait_score: int) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=clickbait_score,
            number={"suffix": " / 100", "font": {"size": 22, "color": "#0F172A"}},
            title={"text": "Clickbait & Style Risk Score", "font": {"size": 14, "color": "#0F172A"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#94A3B8"},
                "bar": {"color": "#4F46E5"},
                "bgcolor": "#F8FAFC",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 35], "color": "#DCFCE7"},
                    {"range": [35, 65], "color": "#FEF3C7"},
                    {"range": [65, 100], "color": "#FEE2E2"},
                ],
            },
        )
    )
    fig.update_layout(
        height=230,
        margin=dict(l=24, r=24, t=44, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif"),
    )
    return fig


def _render_evidence_list(title: str, items: list, badge_class: str, badge_label: str) -> None:
    if not items:
        return
    st.markdown(f"##### {title} ({len(items)})")
    for ev in items:
        src_name = html.escape(str(ev.get("source_name", "Source")))
        src_type = html.escape(str(ev.get("source_type", "")))
        ev_title = html.escape(str(ev.get("title", "")))
        snippet = html.escape(str(ev.get("snippet", "")))
        pub = html.escape(str(ev.get("published_at", "")))
        url = str(ev.get("url", "")).strip()
        nli = ev.get("nli_scores")

        meta_parts = [p for p in [src_type, f"Published: {pub}" if pub else ""] if p]
        meta_html = " · ".join(meta_parts)
        link_html = (
            f' &nbsp;|&nbsp; <a href="{html.escape(url)}" target="_blank" rel="noopener noreferrer" '
            f'style="color:#4F46E5;font-weight:600;text-decoration:none;">Open Source ↗</a>'
            if url.startswith(("http://", "https://"))
            else ""
        )
        nli_html = (
            f'<div style="margin-top:0.35rem;font-size:0.75rem;color:#64748B;">'
            f'NLI Evidence Check — Entailment: {nli["entailment"]}% · '
            f'Neutral: {nli["neutral"]}% · Contradiction: {nli["contradiction"]}%</div>'
            if isinstance(nli, dict)
            else ""
        )
        st.markdown(
            f"""
            <div class="evidence-card">
                <strong style="color:#0F172A;">{src_name}</strong>
                <span class="badge {badge_class}">{badge_label}</span>
                <div style="font-size:0.78rem;color:#64748B;margin:0.18rem 0;">{meta_html}{link_html}</div>
                <div style="font-size:0.88rem;font-weight:600;color:#1E293B;margin-top:0.2rem;">{ev_title}</div>
                <div style="font-size:0.86rem;color:#334155;margin-top:0.15rem;line-height:1.5;">{snippet}</div>
                {nli_html}
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Authentication Gate (Login / Signup — Genuine Backend Protection)
# ---------------------------------------------------------------------------
def render_auth_screen() -> None:
    """Render the executive Login / Signup experience for unauthenticated users."""
    # Hide sidebar on auth screen for clean commercial SaaS look
    st.markdown(
        "<style>[data-testid='stSidebar']{display:none;} "
        "[data-testid='collapsedControl']{display:none;}</style>",
        unsafe_allow_html=True,
    )

    # Check if previous session expired
    if st.session_state.get("auth_flash"):
        st.warning(st.session_state["auth_flash"], icon=":material/schedule:")
        st.session_state["auth_flash"] = ""

    st.markdown('<div style="height:1.2rem;"></div>', unsafe_allow_html=True)
    col_hero, col_spacer, col_form = st.columns([1.22, 0.08, 0.95], vertical_alignment="center")

    with col_hero:
        st.markdown(
            f"""
            <div class="auth-hero anim-in">
                <div class="auth-eyebrow">🛡️ AI Intelligence Platform</div>
                <h1 class="auth-brand">{html.escape(APP_BRAND_NAME)}</h1>
                <p class="auth-official">
                    <strong>{html.escape(OFFICIAL_PROJECT_TITLE)}</strong>
                </p>
                <div class="auth-feat">
                    <strong>Multilingual Transformer Engine (mDeBERTa-v3)</strong>
                    <span>Analyzes English, Tamil, Hindi, Spanish &amp; 100+ languages in real time using genuine PyTorch inference.</span>
                </div>
                <div class="auth-feat">
                    <strong>Independent Evidence-Based Verification</strong>
                    <span>Cross-checks claims against Wikipedia, Wikidata, reputable news feeds &amp; optional fact-check APIs — never guesses.</span>
                </div>
                <div class="auth-feat">
                    <strong>Private, User-Isolated Analysis Workspace</strong>
                    <span>Secure scrypt-hashed accounts, persistent session expiry, personal history starting at #1, and real analytics.</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_form:
        with st.container(border=True):
            mode = st.session_state.get("auth_mode", "login")

            if mode == "login":
                st.markdown(
                    f"""
                    <div style="margin-bottom:0.8rem;">
                        <div style="font-size:0.74rem;font-weight:700;color:#4F46E5;text-transform:uppercase;letter-spacing:0.06em;">
                            {html.escape(APP_BRAND_NAME)}
                        </div>
                        <h2 style="margin:0.2rem 0 0.15rem 0;font-size:1.45rem;font-weight:800;color:#0F172A;">
                            Welcome back
                        </h2>
                        <p style="margin:0;font-size:0.84rem;color:#64748B;">
                            Sign in to access {html.escape(OFFICIAL_PROJECT_TITLE)}.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                with st.form("login_form", clear_on_submit=False):
                    login_email = st.text_input(
                        "Email Address",
                        placeholder="you@example.com",
                        type="email",
                        key="login_email",
                    )
                    login_password = st.text_input(
                        "Password",
                        placeholder="Enter your password",
                        type="password",
                        key="login_password",
                        help="Click the eye icon inside the field to show or hide your password.",
                    )
                    login_submit = st.form_submit_button(
                        "Sign In",
                        type="primary",
                        width="stretch",
                        icon=":material/login:",
                    )

                if login_submit:
                    with st.spinner("Verifying credentials..."):
                        res = authenticate_user(login_email, login_password)
                    if res["ok"]:
                        st.session_state["auth_token"] = res["session_token"]
                        st.session_state["active_page"] = "Dashboard"
                        st.session_state.pop("nav_radio", None)
                        st.session_state["last_result"] = None
                        st.rerun()
                    else:
                        st.error(res["error"], icon=":material/error:")

                st.divider()
                sw1, sw2 = st.columns([1.4, 1], vertical_alignment="center")
                sw1.caption("New to the platform?")
                if sw2.button("Create Account", width="stretch", key="goto_signup_btn"):
                    st.session_state["auth_mode"] = "signup"
                    st.rerun()

            else:
                st.markdown(
                    f"""
                    <div style="margin-bottom:0.8rem;">
                        <div style="font-size:0.74rem;font-weight:700;color:#4F46E5;text-transform:uppercase;letter-spacing:0.06em;">
                            {html.escape(APP_BRAND_NAME)}
                        </div>
                        <h2 style="margin:0.2rem 0 0.15rem 0;font-size:1.45rem;font-weight:800;color:#0F172A;">
                            Create your account
                        </h2>
                        <p style="margin:0;font-size:0.84rem;color:#64748B;">
                            Register for {html.escape(OFFICIAL_PROJECT_TITLE)}.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                with st.form("signup_form", clear_on_submit=False):
                    su_name = st.text_input(
                        "Full Name",
                        placeholder="e.g., Arjun Kumar",
                        key="signup_name",
                    )
                    su_email = st.text_input(
                        "Email Address",
                        placeholder="you@example.com",
                        type="email",
                        key="signup_email",
                    )
                    su_password = st.text_input(
                        "Password",
                        placeholder="At least 8 chars with letter & number",
                        type="password",
                        key="signup_password",
                        help="Click the eye icon inside the field to show or hide your password.",
                    )
                    su_confirm = st.text_input(
                        "Confirm Password",
                        placeholder="Re-enter your password",
                        type="password",
                        key="signup_confirm",
                    )
                    su_submit = st.form_submit_button(
                        "Create Account",
                        type="primary",
                        width="stretch",
                        icon=":material/person_add:",
                    )

                if su_submit:
                    with st.spinner("Creating secure account..."):
                        reg = register_user(su_name, su_email, su_password, su_confirm)
                    if reg["ok"]:
                        login_res = authenticate_user(su_email, su_password)
                        if login_res["ok"]:
                            st.session_state["auth_token"] = login_res["session_token"]
                            st.session_state["auth_mode"] = "login"
                            st.session_state["active_page"] = "Dashboard"
                            st.session_state.pop("nav_radio", None)
                            st.success("Account created! Entering your workspace...")
                            st.rerun()
                    else:
                        st.error(reg["error"], icon=":material/error:")

                st.divider()
                sw1, sw2 = st.columns([1.4, 1], vertical_alignment="center")
                sw1.caption("Already have an account?")
                if sw2.button("Back to Login", width="stretch", key="goto_login_btn"):
                    st.session_state["auth_mode"] = "login"
                    st.rerun()

    st.markdown(
        f'<div class="footer-note">{html.escape(OFFICIAL_PROJECT_TITLE)} · '
        f'Protected with scrypt password hashing &amp; expiring backend sessions ({SESSION_TTL_HOURS}h TTL).</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Enforce Authentication on ALL Protected Views
# ---------------------------------------------------------------------------
current_user = validate_session(st.session_state.get("auth_token"))
if current_user is None:
    if st.session_state.get("auth_token"):
        st.session_state["auth_flash"] = "Your session has expired. Please sign in again."
        _clear_session_data()
    render_auth_screen()
    st.stop()

USER_ID = int(current_user["id"])
USER_NAME = str(current_user["full_name"])
USER_EMAIL = str(current_user["email"])
USER_ROLE = str(current_user.get("role") or "user").lower()
IS_ADMIN = USER_ROLE == "admin"
VISIBLE_NAV_PAGES = (
    NAV_PAGES if IS_ADMIN else [p for p in NAV_PAGES if p != "About Project"]
)
if not IS_ADMIN and st.session_state.get("active_page") == "About Project":
    st.session_state["active_page"] = "Dashboard"
    st.session_state.pop("nav_radio", None)

# ---------------------------------------------------------------------------
# Authenticated Sidebar (Brand + User Profile + Navigation + Status + Logout)
# ---------------------------------------------------------------------------
predictor_info = load_cached_predictor()
user_stats = get_statistics(user_id=USER_ID)
fc_active = _has_fact_check_key()

with st.sidebar:
    st.markdown(
        f"""
        <div class="sb-brand">
            <div class="sb-logo">🛡️</div>
            <div>
                <div class="sb-brand-title">{html.escape(APP_BRAND_NAME)}</div>
                <div class="sb-brand-sub">Multilingual AI Platform</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="sb-profile">
            <div class="sb-avatar">{html.escape(_initials(USER_NAME))}</div>
            <div>
                <div class="sb-name">{html.escape(USER_NAME)}</div>
                <div class="sb-email">{html.escape(USER_EMAIL)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    current_idx = (
        VISIBLE_NAV_PAGES.index(st.session_state["active_page"])
        if st.session_state["active_page"] in VISIBLE_NAV_PAGES
        else 0
    )
    selected_page = st.radio(
        "Navigation",
        options=VISIBLE_NAV_PAGES,
        index=current_idx,
        label_visibility="collapsed",
        key="nav_radio",
    )
    if selected_page != st.session_state["active_page"]:
        st.session_state["active_page"] = selected_page
        st.rerun()

    st.divider()
    mode_label = (
        "Local Fine-Tuned"
        if predictor_info.model_mode == "local_finetuned"
        else "mDeBERTa-v3 (Zero-Shot)"
    )
    fc_label = "Connected" if fc_active else "Optional (not set)"
    st.markdown(
        f"""
        <div class="sb-status">
            <div><span class="dot-green"></span><strong>System Online</strong></div>
            <div style="margin-top:0.35rem;"><strong>Model:</strong> {html.escape(mode_label)}</div>
            <div><strong>Device:</strong> {html.escape(str(predictor_info.device).upper())}</div>
            <div><strong>Fact-Check API:</strong> {html.escape(fc_label)}</div>
            <div><strong>Your Analyses:</strong> {user_stats['total_checks']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div style="height:0.65rem;"></div>', unsafe_allow_html=True)
    if st.button(
        "Sign Out",
        width="stretch",
        icon=":material/logout:",
        key="sidebar_logout_btn",
    ):
        logout_session(st.session_state.get("auth_token"))
        _clear_session_data()
        st.rerun()


# ===========================================================================
# PAGE 1: DASHBOARD
# ===========================================================================
def render_dashboard_page() -> None:
    first_name = USER_NAME.split()[0] if USER_NAME.split() else USER_NAME
    st.markdown(
        f"""
        <div class="page-hero anim-in">
            <div class="page-hero-eyebrow">{html.escape(OFFICIAL_PROJECT_TITLE)}</div>
            <h1>Welcome back, {html.escape(first_name)}</h1>
            <p>{html.escape(APP_BRAND_NAME)} — Your personal overview of multilingual AI analyses and evidence checks.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    stats_data = get_statistics(user_id=USER_ID)
    total = int(stats_data["total_checks"])
    c_real = int(stats_data["class_real_count"])
    c_fake = int(stats_data["class_fake_count"])
    c_mis = int(stats_data["class_misleading_count"])
    c_unv = int(stats_data["class_unverified_count"])

    # Quick actions row
    qa1, qa2, qa3 = st.columns([2.2, 1, 1], vertical_alignment="center")
    with qa1:
        st.markdown("#### Account Analytics Overview")
        st.caption(
            f"Signed in as **{USER_NAME}** (`{USER_EMAIL}`) · "
            f"All metrics below reflect your saved SQLite records only."
        )
    with qa2:
        if st.button(
            "New Analysis",
            type="primary",
            width="stretch",
            icon=":material/add_circle:",
            key="dash_quick_analyze",
        ):
            st.session_state["active_page"] = "Analyze & Verify"
            st.rerun()
    with qa3:
        if st.button(
            "View History",
            width="stretch",
            icon=":material/history:",
            key="dash_quick_history",
        ):
            st.session_state["active_page"] = "History"
            st.rerun()

    # 5 Real KPI Cards (with real percentages, zero hardcoded values!)
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.markdown(
        _kpi_card("Total Analyses", str(total), f"Avg AI conf: {stats_data['average_confidence']:.1f}%", "kpi-accent-indigo"),
        unsafe_allow_html=True,
    )
    k2.markdown(
        _kpi_card("Real", str(c_real), _pct(c_real, total), "kpi-accent-green"),
        unsafe_allow_html=True,
    )
    k3.markdown(
        _kpi_card("Fake", str(c_fake), _pct(c_fake, total), "kpi-accent-red"),
        unsafe_allow_html=True,
    )
    k4.markdown(
        _kpi_card("Misleading", str(c_mis), _pct(c_mis, total), "kpi-accent-amber"),
        unsafe_allow_html=True,
    )
    k5.markdown(
        _kpi_card("Unverified", str(c_unv), _pct(c_unv, total), "kpi-accent-slate"),
        unsafe_allow_html=True,
    )

    st.markdown('<div style="height:0.8rem;"></div>', unsafe_allow_html=True)

    if total == 0:
        with st.container(border=True):
            st.markdown("### No analyses recorded yet")
            st.write(
                "Run your first multilingual claim or news check to populate real classification "
                "charts, language distributions, and activity insights."
            )
            if st.button(
                "Analyze Your First Message",
                type="primary",
                icon=":material/search:",
                key="empty_dash_cta",
            ):
                st.session_state["active_page"] = "Analyze & Verify"
                st.rerun()
        return

    # Charts Row
    ch1, ch2 = st.columns(2)
    with ch1:
        with st.container(border=True):
            labels_cls = [CLASS_REAL, CLASS_FAKE, CLASS_MISLEADING, CLASS_UNVERIFIED]
            vals_cls = [c_real, c_fake, c_mis, c_unv]
            fig_cls = go.Figure(
                go.Pie(
                    labels=labels_cls,
                    values=vals_cls,
                    hole=0.58,
                    marker=dict(colors=["#16A34A", "#DC2626", "#D97706", "#64748B"]),
                    textinfo="label+percent",
                )
            )
            fig_cls.update_layout(
                title=dict(text="Classification Distribution", font=dict(size=15, color="#0F172A")),
                height=315,
                margin=dict(l=12, r=12, t=48, b=12),
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Inter, sans-serif"),
                showlegend=True,
                legend=dict(orientation="h", y=-0.12),
            )
            st.plotly_chart(fig_cls, width="stretch")

    with ch2:
        with st.container(border=True):
            lang_map = stats_data["by_language"]
            fig_lang = go.Figure(
                go.Bar(
                    x=list(lang_map.keys()),
                    y=list(lang_map.values()),
                    marker=dict(color="#4F46E5", line=dict(width=0)),
                    text=list(lang_map.values()),
                    textposition="outside",
                )
            )
            fig_lang.update_layout(
                title=dict(text="Language Distribution", font=dict(size=15, color="#0F172A")),
                height=315,
                xaxis_title="",
                yaxis=dict(title="Analyses", gridcolor="#F1F5F9", rangemode="tozero"),
                margin=dict(l=12, r=12, t=48, b=24),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Inter, sans-serif"),
            )
            st.plotly_chart(fig_lang, width="stretch")

    # Recent Activity + Risk Breakdown
    ra_col, rk_col = st.columns([1.4, 1])
    with ra_col:
        with st.container(border=True):
            st.markdown("#### Recent Activity")
            recent_rows = get_all_predictions(user_id=USER_ID, limit=5)
            for row in recent_rows:
                cls = str(row.get("final_classification") or CLASS_UNVERIFIED)
                _, icon, _, bg, fg = _classification_style(cls)
                preview = str(row["news_text"])
                if len(preview) > 82:
                    preview = preview[:82] + "..."
                st.markdown(
                    f"""
                    <div class="activity-row">
                        <div style="flex:1;min-width:0;">
                            <div class="activity-text">#{row['display_seq']} · {html.escape(preview)}</div>
                            <div class="activity-meta">
                                {html.escape(str(row['detected_language']))} ·
                                AI Style: {html.escape(str(row['prediction_label']))} ({float(row['confidence_score']):.1f}%) ·
                                {html.escape(str(row['created_at']))}
                            </div>
                        </div>
                        <span style="background:{bg};color:{fg};padding:0.22rem 0.65rem;border-radius:999px;font-size:0.75rem;font-weight:700;white-space:nowrap;">
                            {icon} {html.escape(cls)}
                        </span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with rk_col:
        with st.container(border=True):
            risk_order = ["Low", "Medium", "High"]
            risk_counts = [stats_data["by_risk"].get(r, 0) for r in risk_order]
            fig_risk = go.Figure(
                go.Bar(
                    x=risk_order,
                    y=risk_counts,
                    marker=dict(color=["#16A34A", "#D97706", "#DC2626"]),
                    text=risk_counts,
                    textposition="outside",
                )
            )
            fig_risk.update_layout(
                title=dict(text="Combined Risk Levels", font=dict(size=15, color="#0F172A")),
                height=310,
                xaxis_title="",
                yaxis=dict(title="Count", gridcolor="#F1F5F9", rangemode="tozero"),
                margin=dict(l=12, r=12, t=48, b=24),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Inter, sans-serif"),
            )
            st.plotly_chart(fig_risk, width="stretch")


# ===========================================================================
# PAGE 2: ANALYZE & VERIFY
# ===========================================================================
def render_analyze_page() -> None:
    st.markdown(
        f"""
        <div class="page-hero anim-in">
            <div class="page-hero-eyebrow">{html.escape(APP_BRAND_NAME)}</div>
            <h1>Analyze &amp; Verify Content</h1>
            <p>Inspect news articles, headlines, social posts, WhatsApp forwards, or factual claims in English, Tamil, Hindi &amp; more.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.text_area(
            label="News Article, Headline, Social Post, or Claim",
            key="news_input",
            height=165,
            placeholder="Paste text to analyze in English, Tamil (தமிழ்), Hindi (हिन्दी), Spanish, or another supported language...",
        )

        col_lang, col_fv, col_btn, col_clr = st.columns(
            [1.8, 1.55, 1.25, 0.75], vertical_alignment="bottom"
        )
        with col_lang:
            st.selectbox(
                label="Language",
                options=LANGUAGE_OPTIONS,
                key="selected_language",
                help="Keep Auto-Detect enabled or choose a language manually.",
            )
        with col_fv:
            run_evidence = st.checkbox(
                "Cross-check reliable sources",
                value=True,
                help="Queries Wikipedia, Wikidata, Google News RSS, and optional Google Fact Check API.",
            )
        with col_btn:
            analyze_clicked = st.button(
                "Analyze Content",
                type="primary",
                width="stretch",
                icon=":material/search:",
                key="analyze_submit_btn",
            )
        with col_clr:
            st.button(
                "Clear",
                width="stretch",
                on_click=_clear_analysis_input,
                key="analyze_clear_btn",
            )

    if analyze_clicked:
        with st.spinner("Running multilingual Transformer inference & evidence verification..."):
            result = analyze_news(
                raw_text=st.session_state["news_input"],
                selected_language=st.session_state["selected_language"],
                enable_fact_verification=run_evidence,
                save_to_db=True,
                user_id=USER_ID,
            )
        if result["ok"]:
            st.session_state["last_result"] = result
        else:
            st.session_state["last_result"] = None
            st.warning(result["error"], icon=":material/warning:")

    # Results Section
    result = st.session_state.get("last_result")
    if result and result.get("ok") and result.get("user_id") == USER_ID:
        st.markdown('<div style="height:0.6rem;"></div>', unsafe_allow_html=True)
        st.markdown("### Analysis Results")

        pred = result["prediction"]
        lang = result["language"]
        analysis = result["analysis"]
        fv = result.get("fact_verification") or {}
        combined = result.get("combined") or {}
        stats = result["stats"]
        risk = str(result["risk_level"])
        final_cls = str(result.get("final_classification") or CLASS_UNVERIFIED)
        timestamp = str(result.get("created_at", ""))
        verdict = str(fv.get("verdict") or VERDICT_UNVERIFIED)
        ver_conf = fv.get("verification_confidence")
        ver_conf_txt = f"{float(ver_conf):.1f}%" if ver_conf is not None else "N/A (Insufficient Evidence)"
        v_css, v_icon, v_headline, _, _ = _classification_style(final_cls)
        risk_class = f"risk-{risk.lower()}"

        # Compute user's sequential number for this saved analysis
        user_rows = get_all_predictions(user_id=USER_ID)
        seq_map = {r["id"]: r["display_seq"] for r in user_rows}
        display_num = seq_map.get(result.get("id"), len(user_rows))

        # Result Banner (Green / Red / Amber / Slate)
        st.markdown(
            f"""
            <div class="verdict-banner {v_css} anim-in">
                <p class="verdict-title">
                    {v_icon} Classification: {html.escape(v_headline)}
                    <span class="badge {risk_class}">Risk: {html.escape(risk)}</span>
                </p>
                <p class="verdict-sub">
                    {html.escape(str(result.get('analysis_summary', '')))}
                    <br/>
                    Language: <strong>{html.escape(str(lang['name']))}</strong> ({html.escape(str(lang['selection_mode']))})
                    &nbsp;|&nbsp; Evidence Confidence: <strong>{html.escape(ver_conf_txt)}</strong>
                    &nbsp;|&nbsp; Saved as: <strong>#{display_num}</strong>
                    &nbsp;|&nbsp; {html.escape(timestamp)}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if result.get("language_warning"):
            st.info(result["language_warning"], icon=":material/translate:")

        if combined.get("ai_disagrees_with_evidence") and combined.get("disagreement_note"):
            st.warning(combined["disagreement_note"], icon=":material/balance:")

        if (
            lang.get("selection_mode") == "Manual"
            and lang.get("auto_detected_name") not in (None, "Unknown", lang.get("name"))
        ):
            st.caption(
                f"Language note: You selected **{lang['name']}**, while auto-detection estimated "
                f"**{lang['auto_detected_name']}**."
            )

        # Original User Input (safely literal via st.text)
        with st.container(border=True):
            st.markdown("**Original Submitted Text**")
            st.text(str(result.get("cleaned_text", "")))
            trans_info = fv.get("translation_info") or {}
            if trans_info.get("used"):
                st.caption(
                    f"Internally normalized for cross-lingual lookup ({trans_info.get('original_language')} → English via "
                    f"{trans_info.get('provider')}): *{trans_info.get('translated_claim')}*"
                )
            elif str(trans_info.get("status", "")).startswith("fallback"):
                st.caption(f"Translation fallback note: {trans_info.get('status')}")

        # Side-by-side separation: Binary Transformer Style vs Independent Evidence Verification
        c_ai, c_ev = st.columns(2)
        with c_ai:
            with st.container(border=True):
                st.markdown("#### AI Linguistic Prediction *(Binary Style Model)*")
                st.caption(
                    f"`{pred['model_name']}` evaluates tone & semantic patterns only — "
                    "not live factual truth."
                )
                m1, m2 = st.columns(2)
                m1.metric("Style Prediction", f"Likely {pred['label']}")
                m2.metric("Model Confidence", f"{pred['confidence_score']:.1f}%")
                st.caption(
                    f"Detected Tone: **{analysis['sentiment_label']}** · "
                    f"Clickbait Score: **{analysis['clickbait_score']} / 100**"
                )

        with c_ev:
            with st.container(border=True):
                st.markdown("#### Evidence-Based Verification *(Independent)*")
                st.caption(
                    "Four-class verification status (`Real`, `Fake`, `Misleading`, `Unverified`) "
                    "derived from reliable retrieved sources."
                )
                v1, v2 = st.columns(2)
                v1.metric("Verification Status", verdict)
                v2.metric(
                    "Evidence Confidence",
                    f"{float(ver_conf):.1f}%" if ver_conf is not None else "N/A",
                )
                st.caption(
                    f"Agreement: **{str(fv.get('evidence_agreement', 'insufficient')).title()}** · "
                    f"Sources Retrieved: **{len(fv.get('sources') or [])}**"
                )

        # Correct Information callout when verified
        correct_local = str(fv.get("correct_information_local") or "").strip()
        correct_en = str(fv.get("correct_information") or "").strip()
        if correct_local or correct_en:
            if final_cls == CLASS_FAKE:
                st.error(f"**Verified Correct Information:** {correct_local or correct_en}", icon=":material/fact_check:")
            elif final_cls == CLASS_MISLEADING:
                st.warning(f"**Context / Verified Information:** {correct_local or correct_en}", icon=":material/info:")
            else:
                st.success(f"**Verified Context:** {correct_local or correct_en}", icon=":material/verified:")
            if correct_local and correct_en and correct_local != correct_en:
                st.caption(f"English: {correct_en}")

        # Detailed Explanation
        with st.container(border=True):
            st.markdown("#### Explanation & Claim Breakdown")
            exp_local = str(fv.get("explanation") or "")
            exp_en = str(fv.get("explanation_en") or "")
            st.markdown(exp_local)
            if exp_local and exp_en and exp_local != exp_en:
                st.caption(f"**English Explanation:** {exp_en}")

            ca = fv.get("claim_analysis") or {}
            if ca.get("entities") or ca.get("years") or ca.get("dates") or ca.get("numbers"):
                st.caption(
                    f"**Extracted Elements** — Type: `{ca.get('claim_type', 'general')}` | "
                    f"Entities: **{', '.join(ca.get('entities', [])[:6]) or 'None'}** | "
                    f"Years: **{', '.join(ca.get('years', [])) or 'None'}** | "
                    f"Numbers: **{', '.join(ca.get('numbers', [])[:5]) or 'None'}**"
                )

        # Evidence cards & clickable links
        sup_ev = list(fv.get("supporting_evidence") or [])
        con_ev = list(fv.get("contradicting_evidence") or [])
        mix_ev = list(fv.get("mixed_evidence") or [])
        all_sources = list(fv.get("sources") or [])

        if sup_ev or con_ev or mix_ev:
            with st.container(border=True):
                st.markdown("#### Retrieved Evidence")
                _render_evidence_list("Contradicting Evidence", con_ev, "stance-con", "CONTRADICTS")
                _render_evidence_list("Supporting Evidence", sup_ev, "stance-sup", "SUPPORTS")
                _render_evidence_list("Mixed / Inconclusive Evidence", mix_ev, "stance-mix", "MIXED")

        if all_sources:
            with st.container(border=True):
                st.markdown("#### Verified Source Links")
                for src in all_sources:
                    sname = str(src.get("source_name", "Source"))
                    stitle = str(src.get("title", sname))
                    stype = str(src.get("source_type", ""))
                    surl = str(src.get("url", "")).strip()
                    sdate = str(src.get("published_at", "")).strip()
                    stance = str(src.get("stance", "")).upper()
                    date_txt = f" ({sdate})" if sdate else ""
                    if surl.startswith(("http://", "https://")):
                        st.markdown(f"- **[{sname}]({surl})** — {stitle}{date_txt} · *{stype}* `{stance}`")
                    else:
                        st.markdown(f"- **{sname}** — {stitle}{date_txt} · *{stype}* `{stance}`")

        # Charts
        cc1, cc2 = st.columns(2)
        with cc1:
            with st.container(border=True):
                st.plotly_chart(
                    build_probability_chart(
                        float(pred["real_probability"]),
                        float(pred["fake_probability"]),
                    ),
                    width="stretch",
                )
        with cc2:
            with st.container(border=True):
                st.plotly_chart(
                    build_risk_gauge(int(analysis["clickbait_score"])),
                    width="stretch",
                )

        # Linguistic Indicators
        with st.container(border=True):
            st.markdown("#### Linguistic Misinformation Indicators")
            for note in analysis["notes"]:
                st.markdown(f"- {note}")

            warn_words = list(analysis["clickbait_matches"]) + list(analysis["urgency_matches"])
            good_words = list(analysis["credibility_matches"])
            if warn_words or good_words:
                chips_html = ""
                for kw in warn_words:
                    chips_html += f'<span class="keyword-chip chip-warn">⚠ {html.escape(kw)}</span>'
                for kw in good_words:
                    chips_html += f'<span class="keyword-chip chip-good">✓ {html.escape(kw)}</span>'
                st.markdown(f"**Highlighted Cues:** {chips_html}", unsafe_allow_html=True)

            st.caption(
                f"Text Stats — Words: **{stats['word_count']}** | "
                f"Exclamation (`!`): **{stats['exclamation_count']}** | "
                f"Question (`?`): **{stats['question_count']}** | "
                f"Links: **{stats['url_count']}** | "
                f"ALL CAPS: **{stats['uppercase_ratio']}%**"
            )

        # Diagnostics & Feedback
        ret_status = fv.get("retrieval_status") or {}
        if ret_status:
            with st.expander("Source Retrieval Diagnostics"):
                for src_key, info in ret_status.items():
                    st.markdown(f"- **{src_key}:** `{info.get('status')}` — {info.get('message')}")

        rec_id = result.get("id")
        if rec_id is not None:
            with st.expander("Provide Feedback on This Analysis"):
                if rec_id in st.session_state["feedback_saved_for"]:
                    st.success("Thank you! Your feedback has been saved privately to your account.")
                else:
                    fb1, fb2 = st.columns([1, 2])
                    with fb1:
                        agreed = st.radio(
                            "Do you agree with this assessment?",
                            ["Yes", "No"],
                            horizontal=True,
                            key=f"fb_agree_{rec_id}",
                        )
                    with fb2:
                        comment = st.text_input(
                            "Optional note",
                            key=f"fb_comment_{rec_id}",
                            placeholder="e.g., Official circular confirmed otherwise",
                        )
                    if st.button("Save Feedback", key=f"fb_btn_{rec_id}"):
                        correct_label = (
                            None
                            if agreed == "Yes"
                            else ("Real" if pred["label"] == "Fake" else "Fake")
                        )
                        save_feedback(
                            prediction_id=int(rec_id),
                            user_id=USER_ID,
                            user_agreed=agreed,
                            correct_label=correct_label,
                            comment=comment.strip() or None,
                        )
                        st.session_state["feedback_saved_for"].add(rec_id)
                        st.rerun()

    # Non-Sports Multilingual Demonstration Library
    st.markdown('<div style="height:1rem;"></div>', unsafe_allow_html=True)
    with st.expander("Multilingual Demonstration Library (Illustrative Examples — Not Live News)", expanded=True):
        st.caption(
            "These illustrative examples cover health, politics, finance, scams, WhatsApp forwards, "
            "general news, and public announcements across English, Tamil, Hindi, and Spanish. "
            "Click **Load Sample** to send any example directly into the analyzer."
        )
        df_f1, df_f2 = st.columns(2)
        with df_f1:
            sel_topic = st.selectbox("Filter by Topic", DEMO_TOPICS, key="demo_topic_filter")
        with df_f2:
            sel_dlang = st.selectbox("Filter by Language", DEMO_LANGUAGES, key="demo_lang_filter")

        filtered_demos = [
            d for d in DEMO_LIBRARY
            if (sel_topic == "All" or d["topic"] == sel_topic)
            and (sel_dlang == "All" or d["language"] == sel_dlang)
        ]

        if not filtered_demos:
            st.info("No demonstration samples match that filter.")
        else:
            for row_start in range(0, len(filtered_demos), 2):
                cols = st.columns(2)
                for offset in range(2):
                    idx = row_start + offset
                    if idx >= len(filtered_demos):
                        break
                    item = filtered_demos[idx]
                    with cols[offset]:
                        with st.container(border=True):
                            st.markdown(
                                f'<div class="demo-meta">'
                                f'<strong>{html.escape(item["language"])}</strong> · '
                                f'{html.escape(item["topic"])} · '
                                f'<em>{html.escape(item["sample_type"])}</em>'
                                f'</div>'
                                f'<div class="demo-title">{html.escape(item["title"])}</div>',
                                unsafe_allow_html=True,
                            )
                            preview = item["text"]
                            st.caption(preview[:125] + ("..." if len(preview) > 125 else ""))
                            st.button(
                                "Load Sample",
                                key=f"load_demo_{item['language']}_{item['title']}",
                                width="stretch",
                                on_click=_load_demo_sample,
                                args=(item["language"], item["text"]),
                            )


# ===========================================================================
# PAGE 3: USER-SPECIFIC HISTORY (Sequential IDs starting at 1 per user!)
# ===========================================================================
def render_history_page() -> None:
    st.markdown(
        f"""
        <div class="page-hero anim-in">
            <div class="page-hero-eyebrow">{html.escape(APP_BRAND_NAME)}</div>
            <h1>Your Analysis History</h1>
            <p>Private, user-isolated history for <strong>{html.escape(USER_NAME)}</strong>. Record numbering always starts at 1 for your account.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    all_user_rows = get_all_predictions(user_id=USER_ID)

    if not all_user_rows:
        with st.container(border=True):
            st.markdown("### Your history is empty")
            st.write("Analyses you run while signed in will appear here privately.")
            if st.button("Go to Analyze & Verify", type="primary", icon=":material/search:"):
                st.session_state["active_page"] = "Analyze & Verify"
                st.rerun()
        return

    available_langs = ["All"] + sorted({str(r["detected_language"]) for r in all_user_rows})
    with st.container(border=True):
        f1, f2, f3, f4 = st.columns([1.6, 1.2, 1.2, 1.0], vertical_alignment="bottom")
        with f1:
            search_q = st.text_input("Search Text", placeholder="Search your saved analyses...", key="hist_search")
        with f2:
            filter_lang = st.selectbox("Language", available_langs, key="hist_lang")
        with f3:
            filter_cls = st.selectbox("Classification", CLASS_OPTIONS, key="hist_cls")

        filtered_rows = get_all_predictions(
            user_id=USER_ID,
            language=filter_lang,
            classification=filter_cls,
            search_text=search_q,
        )

        # CRITICAL: Always renumber sequentially 1, 2, 3... for displayed view
        # (Never expose raw database primary keys!)
        seq_rows = list(reversed(filtered_rows))
        for display_idx, r in enumerate(seq_rows, start=1):
            r["view_no"] = display_idx
        display_rows = list(reversed(seq_rows))

        with f4:
            if display_rows:
                export_records = [
                    {
                        "No": r["view_no"],
                        "Date / Time": r["created_at"],
                        "Language": r["detected_language"],
                        "Classification": r["final_classification"],
                        "Verification Status": r["verification_verdict"],
                        "AI Style Prediction": r["prediction_label"],
                        "AI Confidence %": r["confidence_score"],
                        "Risk Level": r["risk_level"],
                        "Text": r["news_text"],
                        "Explanation": r["verification_explanation"],
                    }
                    for r in display_rows
                ]
                csv_bytes = pd.DataFrame(export_records).to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Export CSV",
                    data=csv_bytes,
                    file_name="my_analysis_history.csv",
                    mime="text/csv",
                    width="stretch",
                )

    if not display_rows:
        st.warning("No analyses match your search or filters.")
        return

    table_data = [
        {
            "#": int(r["view_no"]),
            "Date / Time": r["created_at"],
            "Language": r["detected_language"],
            "Classification": r["final_classification"],
            "AI Style": f"{r['prediction_label']} ({float(r['confidence_score']):.1f}%)",
            "Risk": r["risk_level"],
            "Submitted Text": (
                str(r["news_text"])[:82] + "..."
                if len(str(r["news_text"])) > 82
                else str(r["news_text"])
            ),
        }
        for r in display_rows
    ]
    st.dataframe(pd.DataFrame(table_data), width="stretch", hide_index=True)

    # Inspect or delete using sequential number (backend still verifies user ownership!)
    seq_to_row = {int(r["view_no"]): r for r in display_rows}
    st.markdown("#### Inspect or Remove an Analysis")
    selected_no = st.selectbox(
        "Select Analysis Number (#)",
        options=[int(r["view_no"]) for r in display_rows],
        key="hist_selected_no",
    )
    chosen = seq_to_row[int(selected_no)]
    saved_cls = str(chosen.get("final_classification") or CLASS_UNVERIFIED)
    saved_verdict = str(chosen.get("verification_verdict") or VERDICT_UNVERIFIED)
    saved_vconf = chosen.get("verification_confidence")
    saved_correct = str(chosen.get("correct_information") or "").strip()
    saved_exp = str(chosen.get("verification_explanation") or "").strip()
    saved_sources = parse_sources_json(chosen.get("verification_sources_json"))
    _, icon, _, bg, fg = _classification_style(saved_cls)

    with st.container(border=True):
        st.markdown(
            f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem;">'
            f'<strong>Analysis #{selected_no}</strong>'
            f'<span style="background:{bg};color:{fg};padding:0.2rem 0.65rem;border-radius:999px;font-size:0.78rem;font-weight:700;">'
            f'{icon} {html.escape(saved_cls)}</span></div>',
            unsafe_allow_html=True,
        )
        st.text(str(chosen["news_text"]))
        st.caption(
            f"Date: {chosen['created_at']} | Language: {chosen['detected_language']} | "
            f"AI Style: {chosen['prediction_label']} ({float(chosen['confidence_score']):.1f}%) | "
            f"Evidence Verdict: {saved_verdict}"
            + (f" ({float(saved_vconf):.1f}%)" if saved_vconf is not None else "")
            + f" | Risk: {chosen['risk_level']}"
        )
        if saved_correct:
            st.markdown(f"**Correct Information:** {saved_correct}")
        if saved_exp:
            st.markdown(f"**Explanation:** {saved_exp}")
        if saved_sources:
            st.markdown("**Saved Sources:**")
            for s in saved_sources:
                surl = str(s.get("url", "")).strip()
                sname = str(s.get("source_name", "Source"))
                stitle = str(s.get("title", sname))
                if surl.startswith(("http://", "https://")):
                    st.markdown(f"- [{sname}]({surl}) — {stitle}")
                else:
                    st.markdown(f"- {sname} — {stitle}")
        st.caption(f"**Linguistic Notes:** {chosen['analysis_notes']}")

        if st.button(f"Delete Analysis #{selected_no}", icon=":material/delete:", key="hist_delete_btn"):
            deleted = delete_prediction(int(chosen["id"]), user_id=USER_ID)
            if deleted:
                if (
                    st.session_state.get("last_result")
                    and st.session_state["last_result"].get("id") == int(chosen["id"])
                ):
                    st.session_state["last_result"] = None
                st.success(f"Analysis #{selected_no} deleted.")
                st.rerun()
            else:
                st.error("Unable to delete this record.")


# ===========================================================================
# PAGE 4: ABOUT PROJECT
# ===========================================================================
def render_about_page() -> None:
    if not IS_ADMIN:
        st.error(
            "Access denied. The About Project section is restricted to authenticated admin users.",
            icon=":material/lock:",
        )
        return

    st.markdown(
        f"""
        <div class="page-hero anim-in">
            <div class="page-hero-eyebrow">Official Project Information</div>
            <h1>{html.escape(OFFICIAL_PROJECT_TITLE)}</h1>
            <p>{html.escape(APP_TAGLINE)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown(
            f"""
            ### Core System Architecture
            The **{APP_BRAND_NAME}** separates **linguistic analysis** from **evidence-based verification** so users always know *what the AI model guessed* versus *what reliable sources actually confirm*.

            1. **Secure User Authentication (`modules/auth.py`)**
               - Passwords hashed with memory-hard `scrypt` + unique 16-byte per-user random salt.
               - Expiring backend session tokens stored as SHA-256 hashes in SQLite (`auth_sessions`).
               - Strict backend `user_id` ownership checks on every history, feedback, delete, and dashboard query.
               - Sequential per-user history numbering (`1, 2, 3, ...`) — raw database keys are never exposed.
            2. **Multilingual Transformer Model (`modules/predictor.py`)**
               - **Active Model:** `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` (MIT License) running on PyTorch.
               - **Architecture:** Multilingual DeBERTa-v3 disentangled-attention Transformer trained on MNLI + XNLI across **100+ languages**.
               - **Binary Linguistic Mode:** Scores wording patterns as *Likely Real* vs. *Likely Fake* (exact probabilities summing to `100.0%`).
               - **Upgrade Ready:** Automatically switches to a fine-tuned `XLM-RoBERTa` or `mBERT` model when placed inside `models/`.
            3. **Independent Evidence Verification (`modules/fact_verifier.py`, `evidence_retriever.py`)**
               - Normalizes non-English claims (e.g., Tamil, Hindi, Spanish) via the free MyMemory API when online.
               - Extracts entities, abbreviations, dates, years, numbers, locations, and claim type.
               - Retrieves real sources from **Wikipedia** (EN & native language), **Wikidata**, **Google News RSS**, and optional **Google Fact Check Tools API**.
               - Reuses the already-loaded `mDeBERTa-v3` NLI model to evaluate `(evidence, claim)` entailment/contradiction.
               - Outputs transparent four-class classification: **`Real`** · **`Fake`** · **`Misleading`** · **`Unverified`**.

            ### Supported Languages
            - Tested and demo-ready: **English, Tamil, Hindi, Spanish**, plus **French, Malayalam** and other languages covered by `mDeBERTa-v3` and `langdetect` (28+ friendly language mappings).
            - Code-mixed text (e.g., Hinglish/Tanglish written in Latin script) may have lower detection precision.

            ### Honest Limitations
            - **Style vs. Truth:** The Transformer alone evaluates linguistic tone, not real-time facts; neutral-sounding false claims require evidence verification.
            - **Unverified When Evidence Is Missing:** If reliable sources are unavailable, outdated, or offline, the system returns **Unverified** (`N/A` confidence) rather than inventing a verdict.
            - **Context Window:** Inputs longer than **512 tokens** (~350–400 words) are truncated to fit the Transformer window.
            - **Optional Fact-Check API:** Set `GOOGLE_FACT_CHECK_API_KEY` in `.env` (locally) or Streamlit Cloud **Secrets** to additionally query PolitiFact, Snopes, AltNews, BoomLive, etc. Never commit API keys to GitHub.
            """
        )


# ---------------------------------------------------------------------------
# Route Authenticated Pages
# ---------------------------------------------------------------------------
page = st.session_state["active_page"]
if page == "Dashboard":
    render_dashboard_page()
elif page == "Analyze & Verify":
    render_analyze_page()
elif page == "History":
    render_history_page()
elif page == "About Project":
    if IS_ADMIN:
        render_about_page()
    else:
        st.session_state["active_page"] = "Dashboard"
        st.session_state.pop("nav_radio", None)
        st.error(
            "Access denied. The About Project section is restricted to authenticated admin users.",
            icon=":material/lock:",
        )
else:
    render_dashboard_page()

st.markdown(
    f'<div class="footer-note">{html.escape(OFFICIAL_PROJECT_TITLE)} · '
    f'Signed in as {html.escape(USER_EMAIL)} · Session expires {html.escape(str(current_user.get("expires_at", "")))}</div>',
    unsafe_allow_html=True,
)
