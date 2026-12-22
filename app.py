"""Streamlit Web Interface for the Multilingual Fake News Detection System.

Run with:
    streamlit run app.py
"""

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import LANGUAGE_NAMES
from modules.database import (
    delete_prediction,
    get_all_predictions,
    get_statistics,
    init_db,
    save_feedback,
)
from modules.pipeline import analyze_news
from modules.predictor import get_predictor

# ---------------------------------------------------------------------------
# Page Setup & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Multilingual Fake News Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2.5rem;
        max-width: 1120px;
    }
    .app-header {
        background: linear-gradient(120deg, #1E3A5F 0%, #2C5F8A 100%);
        color: #FFFFFF;
        padding: 1.4rem 1.7rem;
        border-radius: 12px;
        margin-bottom: 1.2rem;
    }
    .app-header h1 {
        margin: 0;
        font-size: 1.7rem;
        font-weight: 700;
        color: #FFFFFF;
    }
    .app-header p {
        margin: 0.35rem 0 0 0;
        font-size: 0.95rem;
        color: #E2ECF5;
    }
    .result-banner {
        padding: 1.1rem 1.35rem;
        border-radius: 10px;
        margin: 0.7rem 0 1rem 0;
        border-left: 6px solid;
    }
    .banner-real {
        background-color: #EDF7F1;
        border-color: #1F8A55;
        color: #123D28;
    }
    .banner-fake {
        background-color: #FDF0F0;
        border-color: #C93B3B;
        color: #4D1818;
    }
    .banner-title {
        font-size: 1.35rem;
        font-weight: 700;
        margin: 0;
    }
    .banner-sub {
        font-size: 0.92rem;
        margin: 0.25rem 0 0 0;
        opacity: 0.9;
    }
    .risk-badge {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-left: 0.5rem;
        vertical-align: middle;
    }
    .risk-low { background: #D1F0DF; color: #145A32; }
    .risk-medium { background: #FCECC9; color: #7D5106; }
    .risk-high { background: #FAD7D7; color: #781D1D; }
    .keyword-chip {
        display: inline-block;
        padding: 0.18rem 0.6rem;
        border-radius: 6px;
        font-size: 0.82rem;
        margin: 0.15rem 0.25rem 0.15rem 0;
        font-weight: 500;
    }
    .chip-warn { background: #FDE8E8; color: #8B1E1E; border: 1px solid #F5BABA; }
    .chip-good { background: #E6F4EC; color: #1B5E3A; border: 1px solid #B7DEC8; }
    .stTextArea textarea {
        font-size: 0.98rem;
        border-radius: 8px;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sample Articles for Easy College Viva Demo
# ---------------------------------------------------------------------------
DEMO_SAMPLES = {
    "English — Credible News": (
        "Auto-Detect",
        "According to an official statement released by the Ministry of Health on Monday, "
        "a new public vaccination campaign will begin next month across government hospitals. "
        "Researchers confirmed the schedule in a peer-reviewed report published at "
        "https://example.org/health-report.",
    ),
    "English — Fake / Clickbait": (
        "Auto-Detect",
        "SHOCKING!!! Miracle cure doctors hide from the public!! "
        "Drink warm lemon water to get a 100% cure overnight! "
        "SHARE BEFORE DELETED and forward immediately to everyone you know!!!",
    ),
    "Hindi — Suspicious Forward": (
        "Hindi",
        "तुरंत शेयर करें! चमत्कारी इलाज से एक दिन में हर बीमारी खत्म हो जाएगी, "
        "यह वीडियो डिलीट होने से पहले सभी को भेजें।",
    ),
    "Spanish — Credible News": (
        "Spanish",
        "Según un comunicado oficial del Ministerio de Salud, la nueva campaña de "
        "vacunación comenzará el próximo mes en los hospitales públicos del país.",
    ),
}

LANGUAGE_OPTIONS = ["Auto-Detect"] + sorted(LANGUAGE_NAMES.values())


# ---------------------------------------------------------------------------
# Cached Resources & Session Defaults
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_cached_predictor():
    """Load the Transformer model once and reuse it across clicks."""
    predictor = get_predictor()
    return predictor


init_db()

if "news_input" not in st.session_state:
    st.session_state["news_input"] = ""
if "selected_language" not in st.session_state:
    st.session_state["selected_language"] = "Auto-Detect"
if "last_result" not in st.session_state:
    st.session_state["last_result"] = None
if "feedback_saved_for" not in st.session_state:
    st.session_state["feedback_saved_for"] = set()


def _load_sample(sample_lang: str, sample_text: str) -> None:
    """Callback to populate the input box with a demo sample."""
    st.session_state["selected_language"] = sample_lang
    st.session_state["news_input"] = sample_text
    st.session_state["last_result"] = None


def _clear_input() -> None:
    """Callback to clear the input box and previous result."""
    st.session_state["news_input"] = ""
    st.session_state["selected_language"] = "Auto-Detect"
    st.session_state["last_result"] = None


# ---------------------------------------------------------------------------
# Chart Helpers (Plotly)
# ---------------------------------------------------------------------------
def build_probability_chart(real_prob: float, fake_prob: float) -> go.Figure:
    """Horizontal stacked/grouped bar comparing Real vs Fake probability."""
    fig = go.Figure(
        go.Bar(
            x=[real_prob, fake_prob],
            y=["Likely Real", "Likely Fake"],
            orientation="h",
            marker_color=["#1F8A55", "#C93B3B"],
            text=[f"{real_prob:.1f}%", f"{fake_prob:.1f}%"],
            textposition="auto",
        )
    )
    fig.update_layout(
        title="AI Probability Breakdown",
        height=230,
        margin=dict(l=10, r=20, t=42, b=18),
        xaxis=dict(range=[0, 100], title="Probability (%)"),
        yaxis=dict(title=""),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_risk_gauge(clickbait_score: int) -> go.Figure:
    """Gauge chart visualizing the style/clickbait suspicion score (0-100)."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=clickbait_score,
            number={"suffix": " / 100", "font": {"size": 22}},
            title={"text": "Clickbait & Style Score"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#1E3A5F"},
                "steps": [
                    {"range": [0, 35], "color": "#D1F0DF"},
                    {"range": [35, 65], "color": "#FCECC9"},
                    {"range": [65, 100], "color": "#FAD7D7"},
                ],
            },
        )
    )
    fig.update_layout(
        height=230,
        margin=dict(l=20, r=20, t=45, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
predictor_info = load_cached_predictor()
db_stats = get_statistics()

with st.sidebar:
    st.markdown("### System Status")
    mode_label = (
        "Local Fine-Tuned Model"
        if predictor_info.model_mode == "local_finetuned"
        else "Pretrained Multilingual (Zero-Shot)"
    )
    st.caption(f"**Mode:** {mode_label}")
    st.caption(f"**Model:** `{predictor_info.model_name}`")
    st.caption(f"**Device:** `{str(predictor_info.device).upper()}`")
    st.caption(f"**Saved Checks:** `{db_stats['total_checks']}` (SQLite)")

    st.divider()
    st.markdown("### Quick Demo Samples")
    st.caption("Load sample text to test quickly:")
    for sample_title, (s_lang, s_text) in DEMO_SAMPLES.items():
        st.button(
            sample_title,
            key=f"demo_{sample_title}",
            width="stretch",
            on_click=_load_sample,
            args=(s_lang, s_text),
        )

    st.divider()
    st.info(
        "**Note:** This system checks linguistic and misinformation patterns. "
        "It does not verify live breaking news against the internet.",
        icon="ℹ️",
    )


# ---------------------------------------------------------------------------
# Main Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="app-header">
        <h1>🛡️ Multilingual Fake News Detection &amp; Misinformation Analysis</h1>
        <p>Transformer-based NLP tool that analyzes news text across languages and explains suspicious indicators.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_analyze, tab_history, tab_dashboard, tab_about = st.tabs(
    ["Analyze News", "History", "Dashboard", "About"]
)


# ===========================================================================
# TAB 1: ANALYZE NEWS
# ===========================================================================
with tab_analyze:
    st.subheader("Check a News Headline, Article, or Message")
    st.text_area(
        label="News Text",
        key="news_input",
        height=170,
        placeholder="Paste a news headline, paragraph, or forwarded message in English, Hindi, Tamil, Spanish, or another language...",
    )

    col_lang, col_btn, col_clear = st.columns([2.2, 1.3, 0.8], vertical_alignment="bottom")
    with col_lang:
        st.selectbox(
            label="Language Selection",
            options=LANGUAGE_OPTIONS,
            key="selected_language",
            help="Leave on Auto-Detect to identify the language automatically, or pick one manually.",
        )
    with col_btn:
        analyze_clicked = st.button(
            "Analyze News",
            type="primary",
            width="stretch",
            icon="🔍",
        )
    with col_clear:
        st.button(
            "Clear",
            width="stretch",
            on_click=_clear_input,
        )

    if analyze_clicked:
        with st.spinner("Analyzing text with the multilingual Transformer model..."):
            result = analyze_news(
                raw_text=st.session_state["news_input"],
                selected_language=st.session_state["selected_language"],
                save_to_db=True,
            )
        if result["ok"]:
            st.session_state["last_result"] = result
        else:
            st.session_state["last_result"] = None
            st.warning(result["error"])

    # Display Results Section
    result = st.session_state.get("last_result")
    if result and result.get("ok"):
        st.divider()
        st.subheader("Analysis Results")

        pred = result["prediction"]
        lang = result["language"]
        analysis = result["analysis"]
        stats = result["stats"]
        risk = str(result["risk_level"])

        is_fake = pred["label"] == "Fake"
        banner_class = "banner-fake" if is_fake else "banner-real"
        headline_text = "Likely Fake / Misinformation" if is_fake else "Likely Real / Credible"
        risk_class = f"risk-{risk.lower()}"

        # Result Banner
        st.markdown(
            f"""
            <div class="result-banner {banner_class}">
                <p class="banner-title">
                    {headline_text}
                    <span class="risk-badge {risk_class}">Risk: {html.escape(risk)}</span>
                </p>
                <p class="banner-sub">
                    AI Confidence: <strong>{pred['confidence_score']:.1f}%</strong>
                    &nbsp;|&nbsp; Language: <strong>{html.escape(str(lang['name']))}</strong> ({html.escape(str(lang['selection_mode']))})
                    &nbsp;|&nbsp; Saved Record ID: <strong>#{result['id']}</strong>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Gentle warning if manual language differs from auto-detected language
        if (
            lang.get("selection_mode") == "Manual"
            and lang.get("auto_detected_name") not in (None, "Unknown", lang.get("name"))
        ):
            st.caption(
                f"Note: You selected **{lang['name']}**, while auto-detection estimated "
                f"**{lang['auto_detected_name']}**."
            )

        # 4 KPI Cards
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Prediction", f"Likely {pred['label']}")
        m2.metric("Confidence", f"{pred['confidence_score']:.1f}%")
        m3.metric("Language", str(lang["name"]))
        m4.metric("Clickbait Score", f"{analysis['clickbait_score']} / 100")

        # Charts
        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            st.plotly_chart(
                build_probability_chart(
                    float(pred["real_probability"]),
                    float(pred["fake_probability"]),
                ),
                width="stretch",
            )
        with chart_col2:
            st.plotly_chart(
                build_risk_gauge(int(analysis["clickbait_score"])),
                width="stretch",
            )

        # Misinformation Analysis Details
        with st.container(border=True):
            st.markdown("#### Misinformation Analysis")
            st.markdown(f"**Detected Tone:** {analysis['sentiment_label']}")

            for note in analysis["notes"]:
                st.markdown(f"- {note}")

            # Keyword Chips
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
                f"ALL CAPS: **{stats['uppercase_ratio']}%** | "
                f"Model: `{pred['model_name']}`"
            )

        # Optional User Feedback Box
        rec_id = result["id"]
        if rec_id is not None:
            with st.expander("Was this prediction helpful? (Optional Feedback)"):
                if rec_id in st.session_state["feedback_saved_for"]:
                    st.success("Thank you! Your feedback has been saved to SQLite.")
                else:
                    fb_col1, fb_col2 = st.columns([1, 2])
                    with fb_col1:
                        agreed = st.radio(
                            "Do you agree with this result?",
                            ["Yes", "No"],
                            horizontal=True,
                            key=f"fb_agree_{rec_id}",
                        )
                    with fb_col2:
                        comment = st.text_input(
                            "Optional comment",
                            key=f"fb_comment_{rec_id}",
                            placeholder="e.g., This was satire / Verified on official site",
                        )
                    if st.button("Save Feedback", key=f"fb_btn_{rec_id}"):
                        correct_label = (
                            None
                            if agreed == "Yes"
                            else ("Real" if pred["label"] == "Fake" else "Fake")
                        )
                        save_feedback(
                            prediction_id=rec_id,
                            user_agreed=agreed,
                            correct_label=correct_label,
                            comment=comment.strip() or None,
                        )
                        st.session_state["feedback_saved_for"].add(rec_id)
                        st.rerun()


# ===========================================================================
# TAB 2: HISTORY
# ===========================================================================
with tab_history:
    st.subheader("Past Analyses")
    all_rows_unfiltered = get_all_predictions()

    if not all_rows_unfiltered:
        st.info("No analyses saved yet. Check a news article in the **Analyze News** tab to get started.")
    else:
        available_langs = ["All"] + sorted(
            {str(r["detected_language"]) for r in all_rows_unfiltered}
        )
        f1, f2, f3 = st.columns([1.5, 1.5, 1.2], vertical_alignment="bottom")
        with f1:
            filter_lang = st.selectbox("Filter by Language", available_langs)
        with f2:
            filter_label = st.selectbox("Filter by Prediction", ["All", "Real", "Fake"])

        filtered_rows = get_all_predictions(
            language=filter_lang,
            label=filter_label,
        )
        df = pd.DataFrame(filtered_rows)

        with f3:
            if not df.empty:
                csv_bytes = df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Export CSV",
                    data=csv_bytes,
                    file_name="fakenews_history.csv",
                    mime="text/csv",
                    width="stretch",
                )

        if df.empty:
            st.warning("No records match the selected filters.")
        else:
            display_df = df[
                [
                    "id",
                    "created_at",
                    "detected_language",
                    "prediction_label",
                    "confidence_score",
                    "risk_level",
                    "clickbait_score",
                    "sentiment_label",
                    "news_text",
                ]
            ].copy()
            display_df["news_text"] = display_df["news_text"].apply(
                lambda s: s[:95] + "..." if len(str(s)) > 95 else str(s)
            )
            display_df.columns = [
                "ID",
                "Date / Time",
                "Language",
                "Prediction",
                "Confidence %",
                "Risk",
                "Clickbait",
                "Tone",
                "News Preview",
            ]
            st.dataframe(display_df, width="stretch", hide_index=True)

            st.markdown("#### Inspect or Delete a Record")
            selected_id = st.selectbox(
                "Choose Record ID",
                options=df["id"].tolist(),
                key="history_selected_id",
            )
            chosen_row = df[df["id"] == selected_id].iloc[0]
            with st.container(border=True):
                st.markdown(f"**Full Text (ID #{selected_id}):**")
                st.text(str(chosen_row["news_text"]))
                st.caption(
                    f"Language: {chosen_row['detected_language']} | "
                    f"Prediction: {chosen_row['prediction_label']} ({chosen_row['confidence_score']}%) | "
                    f"Risk: {chosen_row['risk_level']} | Model: {chosen_row['model_name']}"
                )
                st.markdown(f"**Analysis Notes:** {chosen_row['analysis_notes']}")
                if st.button(f"Delete Record #{selected_id}", type="secondary"):
                    delete_prediction(int(selected_id))
                    if (
                        st.session_state.get("last_result")
                        and st.session_state["last_result"].get("id") == int(selected_id)
                    ):
                        st.session_state["last_result"] = None
                    st.success(f"Record #{selected_id} deleted.")
                    st.rerun()


# ===========================================================================
# TAB 3: ANALYTICS DASHBOARD
# ===========================================================================
with tab_dashboard:
    st.subheader("Analytics Dashboard")
    stats_data = get_statistics()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Checks", stats_data["total_checks"])
    k2.metric("Likely Real", stats_data["real_count"])
    k3.metric("Likely Fake", stats_data["fake_count"])
    k4.metric("Avg. Confidence", f"{stats_data['average_confidence']:.1f}%")

    if stats_data["total_checks"] == 0:
        st.info("Analyze at least one news item to populate the charts.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            fig_pie = go.Figure(
                go.Pie(
                    labels=["Likely Real", "Likely Fake"],
                    values=[stats_data["real_count"], stats_data["fake_count"]],
                    hole=0.45,
                    marker_colors=["#1F8A55", "#C93B3B"],
                )
            )
            fig_pie.update_layout(
                title="Real vs. Fake Distribution",
                height=320,
                margin=dict(l=10, r=10, t=45, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_pie, width="stretch")

        with c2:
            lang_map = stats_data["by_language"]
            fig_lang = go.Figure(
                go.Bar(
                    x=list(lang_map.keys()),
                    y=list(lang_map.values()),
                    marker_color="#2C5F8A",
                )
            )
            fig_lang.update_layout(
                title="Checks by Language",
                height=320,
                xaxis_title="Language",
                yaxis_title="Count",
                margin=dict(l=10, r=10, t=45, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_lang, width="stretch")

        risk_order = ["Low", "Medium", "High"]
        risk_counts = [stats_data["by_risk"].get(r, 0) for r in risk_order]
        fig_risk = go.Figure(
            go.Bar(
                x=risk_order,
                y=risk_counts,
                marker_color=["#1F8A55", "#D9921E", "#C93B3B"],
            )
        )
        fig_risk.update_layout(
            title="Risk Level Breakdown",
            height=280,
            xaxis_title="Risk Level",
            yaxis_title="Count",
            margin=dict(l=10, r=10, t=45, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_risk, width="stretch")


# ===========================================================================
# TAB 4: ABOUT / METHODOLOGY
# ===========================================================================
with tab_about:
    st.subheader("About This Project")
    st.markdown(
        """
        **Title:** Transformer-Based Multilingual Fake News Detection and Misinformation Analysis System

        #### How It Works (Simple 5-Step Flow)
        1. **Text Cleaning & Validation** — Cleans whitespace and checks that enough words are provided.
        2. **Language Detection** — Automatically identifies the language using `langdetect` (or uses your manual selection).
        3. **Multilingual Transformer Prediction** — Reads the text using a multilingual Transformer (`mDeBERTa-v3` zero-shot mode by default, or your fine-tuned `XLM-RoBERTa`/`mBERT` saved in `models/`) and outputs Real vs. Fake probabilities.
        4. **Explainable Misinformation Analysis** — Flags sensational/clickbait wording, urgency cues, punctuation spikes, ALL CAPS usage (for cased languages), and source/link indicators.
        5. **SQLite History & Analytics** — Saves every result locally in `data/fakenews.db` to power the History table and Dashboard charts.

        #### Active Multilingual Transformer Model
        - **Default Model (Active Now):** `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` (MIT License)
        - **Architecture:** Multilingual DeBERTa-v3 (`base`, disentangled attention Transformer) trained on **100+ languages** using the MNLI + XNLI Natural Language Inference datasets.
        - **How Prediction Works (Zero-Shot NLI):** For each input text, the model evaluates two hypotheses:
          1. *"This text is a credible and factual news report."* → **Real**
          2. *"This text is fake news, misinformation, or a hoax."* → **Fake**
          The scores `(entailment − contradiction)` are normalized via `softmax` into **Real %** and **Fake %** adding up to **100%**.
        - **Optional Fine-Tuned Upgrade:** Whenever you save your own fine-tuned `XLM-RoBERTa` or `mBERT` model (`config.json` + weights) inside the `models/` folder, the backend switches to it automatically without changing UI code.

        #### Model Limitations (Important for Evaluation & Viva)
        - **Style vs. Live Facts:** Checks linguistic/semantic patterns, **not** live real-world truth or breaking news from the internet.
        - **Zero-Shot Bias Across Languages:** Because it was trained on general inference (NLI) rather than region-specific fake news datasets, accuracy is strongest on English/high-resource news and weaker on short non-English WhatsApp forwards (e.g., Hindi/Tamil hoaxes) until fine-tuned.
        - **Context Length Limit:** Inputs longer than **512 tokens** (~350–400 words) are truncated to fit the Transformer window.
        - **Code-Mixed & Sarcastic Text:** Hinglish/Tanglish (regional languages typed in English letters), subtle satire, and neutral-sounding fabricated claims are difficult for any automated text model.
        - **No Source Reputation Verification:** Detecting a URL or `"according to"` phrase is a structural cue only — it does not confirm whether the cited website is genuinely trustworthy.
        """
    )
