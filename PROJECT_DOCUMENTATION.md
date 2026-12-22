# Project Documentation
## Transformer-Based Multilingual Fake News Detection and Misinformation Analysis System

---

## 1. Abstract

Online misinformation and fake news spread rapidly across social media and messaging platforms in many languages. Most simple fake news detectors only work on English text and return a single "Real" or "Fake" label without explaining *why* a message looks suspicious.

This final-year CSE project implements a **simple, beginner-friendly, functional web application** built completely in Python that:
1. Accepts news headlines, articles, or forwarded messages in **multiple languages** (with automatic language detection or manual selection).
2. Classifies the text using a pretrained **multilingual Transformer model** (`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`) with an automatic upgrade hook for locally fine-tuned models (`XLM-RoBERTa` / `mBERT`).
3. Provides **explainable misinformation analysis** — detecting clickbait phrasing, urgency/share-pressure cues, excessive punctuation, ALL CAPS emphasis (for cased languages), and source/URL indicators.
4. Stores every check and optional user feedback in a local **SQLite database** (`data/fakenews.db`) to power **History** browsing, CSV export, and an interactive **Analytics Dashboard**.

Automated end-to-end testing passed **33 / 33 checks** across edge cases, 12 multilingual samples (*English, Hindi, Spanish, French, Tamil, Malayalam, Hinglish, and manual language override*), SQLite integrity, and Streamlit UI interactions.

---

## 2. Problem Statement & Objectives

### Problem Statement
- Fake news and misleading forwards appear in regional and global languages, not just English.
- Rule-only keyword filters fail when wording changes, while black-box AI models give predictions without human-readable explanations.
- Beginner-friendly, offline-capable tools with transparent evaluation are hard for students and non-technical users to run locally.

### Project Objectives
1. Build a clean, responsive web application requiring no complex multi-server setup.
2. Detect the input language automatically (or honor a user's manual selection).
3. Perform Transformer-based multilingual Real vs. Fake classification with confidence percentages summing to `100.0%`.
4. Supplement AI predictions with interpretable misinformation indicators and a combined **Low / Medium / High** risk level.
5. Persist results in a relational SQLite database with filtering, CSV export, deletion, feedback capture, and dashboard charts.
6. Verify reliability across multiple languages, edge cases, and UI flows through automated testing.

---

## 3. Technology Stack & Environment

| Layer | Technology | Version | Purpose |
| :--- | :--- | :---: | :--- |
| Language | Python | `3.12.2` | Single language across UI, AI, backend, and DB |
| Web UI | Streamlit | `1.69.0` | Interactive browser interface, tabs, sidebar, caching |
| Deep Learning | PyTorch (CPU) | `2.16.0+cpu` | Tensor computation & Transformer inference |
| NLP / Transformer | Hugging Face `transformers` | `5.27.1` | Loads `mDeBERTa-v3` (and local fine-tuned models) |
| Tokenizer Support | `sentencepiece` | `0.2.3` | Subword tokenization for multilingual models |
| Language Detection | `langdetect` | `1.0.9` | Identifies ISO language codes across scripts |
| Data & Metrics | `pandas`, `numpy`, `scikit-learn`, `datasets` | `3.1.2`, `2.5.5`, `1.10.0`, `5.2.0` | Tabular display, CSV export, training/eval readiness |
| Visualization | `plotly`, `matplotlib` | `7.2.0`, `3.11.2` | Interactive gauges, bar charts, donut charts |
| Database | SQLite (`sqlite3`) | `3.43.1` | Zero-setup local relational database |

*Virtual Environment:* Stored outside OneDrive at `%USERPROFILE%\venvs\fakenews_venv` to avoid slow cloud syncing of package files.

---

## 4. System Architecture

The application follows a clean **4-layer modular architecture**:

```mermaid
flowchart TD
    U["User (Web Browser)"] --> UI["Presentation Layer: Streamlit (app.py)"]
    UI --> PL["Pipeline Coordinator (modules/pipeline.py)"]

    subgraph Processing["Backend Processing Modules"]
        PL --> PP["preprocessor.py\n(Clean, Validate, Stats)"]
        PP --> LD["language_detector.py\n(Auto-Detect / Manual Override)"]
        LD --> PR["predictor.py\n(Multilingual Transformer)"]
        LD --> AN["analyzer.py\n(Misinformation Cues & Risk)"]
    end

    PR --> M["Model Layer\nmDeBERTa-v3-base-mnli-xnli\n(or Local Fine-Tuned in models/)"]
    PR --> RC["Result Combiner\n(Label, Confidence, Risk, Notes)"]
    AN --> RC
    RC --> DB[("Data Layer: SQLite\ndata/fakenews.db")]
    RC --> UI
    DB --> HI["History Tab & Analytics Dashboard"]
    HI --> UI
```

### Database Schema (Entity-Relationship Diagram)

```mermaid
erDiagram
    PREDICTIONS ||--o{ USER_FEEDBACK : "receives"
    PREDICTIONS {
        int id PK "Auto-increment ID"
        text news_text "Cleaned article or message"
        text detected_language "e.g., English, Hindi, Spanish"
        text prediction_label "Real or Fake"
        float confidence_score "0.0 to 100.0"
        text risk_level "Low, Medium, or High"
        int clickbait_score "0 to 100"
        text sentiment_label "Neutral / Promotional / Alarmist"
        text analysis_notes "Pipe-separated clue explanations"
        text model_name "Active Transformer model name"
        text created_at "YYYY-MM-DD HH:MM:SS"
    }
    USER_FEEDBACK {
        int id PK "Auto-increment ID"
        int prediction_id FK "References PREDICTIONS.id (CASCADE)"
        text user_agreed "Yes or No"
        text correct_label "Optional corrected label"
        text comment "Optional user note"
        text created_at "YYYY-MM-DD HH:MM:SS"
    }
```

---

## 5. Module-by-Module Explanation

| File | Responsibility | Key Functions / Classes |
| :--- | :--- | :--- |
| `config.py` | Central configuration & keyword lists | Paths, `DEFAULT_MULTILINGUAL_MODEL`, `MAX_TOKEN_LENGTH=512`, `MIN_TEXT_LENGTH=15`, `MIN_WORD_COUNT=3`, `LANGUAGE_NAMES`, `CASED_LANGUAGES`, clickbait/urgency/credibility phrase lists |
| `modules/preprocessor.py` | Text cleaning, validation & surface stats | `clean_text()`, `validate_text()`, `extract_text_stats()` |
| `modules/language_detector.py` | Deterministic language identification | `detect_language()` (fixed `DetectorFactory.seed = 0`, safe fallback to `"Unknown"`) |
| `modules/predictor.py` | Dual-mode multilingual Transformer inference | `has_local_finetuned_model()`, `FakeNewsPredictor` (`load_model`, `_predict_zero_shot`, `_predict_finetuned`, `predict`), `get_predictor()` |
| `modules/analyzer.py` | Explainable style/misinformation cues & risk scoring | `_find_matching_phrases()`, `analyze_misinformation()`, `calculate_risk_level()` |
| `modules/database.py` | SQLite persistence (safe connection closing) | `get_connection()`, `init_db()`, `save_prediction()`, `get_all_predictions()`, `get_prediction_by_id()`, `delete_prediction()`, `save_feedback()`, `get_statistics()` |
| `modules/pipeline.py` | Single coordinator entry point for UI/tests | `_resolve_language()`, `analyze_news()` |
| `app.py` | Streamlit web application (4 tabs + sidebar) | Demo sample loader, Analyze News, History (filter/CSV/inspect/delete), Dashboard (KPIs + 3 Plotly charts), About & Model Limitations |
| `test_backend.py` | Quick backend smoke test script | `main()` |
| `run_full_tests.py` | Comprehensive automated test suite (33 checks) | `run_edge_case_tests()`, `run_multilingual_tests()`, `run_database_tests()`, `run_ui_tests()` |
| `run_app.ps1` | One-command Windows launcher | Starts Streamlit using `fakenews_venv` |

---

## 6. Algorithms Used

### Algorithm 1: Input Cleaning & Validation (`preprocessor.py`)
1. Remove invisible ASCII control characters using regex; collapse tabs/newlines/multiple spaces into single spaces.
2. Reject empty strings.
3. Reject inputs shorter than **15 characters** or fewer than **3 words**.
4. Reject inputs containing fewer than **3 Unicode alphabetic letters** (`ch.isalpha()`), preventing numbers/punctuation/emojis-only strings from being scored across any script.
5. Extract statistics: character count, word count, `!` count, `?` count, URL count, and uppercase word ratio (computed after stripping URLs).

### Algorithm 2: Language Detection & Manual Override (`language_detector.py`, `pipeline.py`)
1. Fix `langdetect.DetectorFactory.seed = 0` for reproducible output.
2. Compute top language candidate and probability.
3. Map ISO code (e.g., `hi`, `ta`, `ml`, `es`) to friendly name and mark `is_cased` (`True` only for languages with uppercase/lowercase letters so scripts like Hindi/Tamil/Malayalam are not unfairly penalized).
4. If the user manually picks a language in the UI, use that selection while keeping `auto_detected_name` to display a gentle mismatch note when applicable.

### Algorithm 3: Multilingual Transformer Classification (`predictor.py`)
**Active Mode — Zero-Shot Natural Language Inference (NLI)** using `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`:
1. Truncate input to `MAX_TOKEN_LENGTH = 512` tokens.
2. Build two `(premise, hypothesis)` pairs:
   - $H_{\text{real}}$: *"This text is a credible and factual news report."*
   - $H_{\text{fake}}$: *"This text is fake news, misinformation, or a hoax."*
3. Run a forward pass with `torch.no_grad()` in `model.eval()` mode to obtain logits `[entailment, neutral, contradiction]`.
4. Read `entailment` and `contradiction` indices dynamically from `model.config.label2id`.
5. Compute discriminative score per hypothesis:
   $$s_i = \text{logit}_{\text{entailment}}(i) - \text{logit}_{\text{contradiction}}(i)$$
6. Normalize $[s_{\text{real}}, s_{\text{fake}}]$ via **Softmax**:
   $$P(\text{Fake}) = \frac{e^{s_{\text{fake}}}}{e^{s_{\text{real}}} + e^{s_{\text{fake}}}}, \quad P(\text{Real}) = 1 - P(\text{Fake})$$
7. Round `fake_pct = round(P(Fake) * 100, 1)` and `real_pct = round(100.0 - fake_pct, 1)` so probabilities always sum to **100.0%**.

**Upgrade Mode — Local Fine-Tuned Classifier:**
When `models/config.json` is present, `FakeNewsPredictor` automatically switches to single-pass sequence classification on the saved `XLM-RoBERTa` / `mBERT` model and maps `id2label` dynamically to `Real` / `Fake`.

### Algorithm 4: Explainable Misinformation Analysis & Combined Risk (`analyzer.py`)
1. Initialize `score = 0`.
2. Add points for:
   - Clickbait phrases matched: `+min(40, count × 18)`
   - Urgency / share-pressure phrases matched: `+min(35, count × 20)`
   - Exclamation marks (`>= 2`): `+min(20, excl_count × 6)`
   - Repeated question marks (`>= 3`): `+10`
   - ALL CAPS word ratio (only if `is_cased` is `True`): `+20` (`>= 40%`) or `+12` (`>= 20%`)
   - Short context (`< 12` words): `+8`
3. Subtract points for credibility cues:
   - Source/attribution phrases: `-min(18, count × 8)`
   - URLs present: `-5` *(with note to verify the linked domain)*
4. Clamp `clickbait_score` to `[0, 100]`.
5. Assign tone label: `Alarmist / Negative`, `Promotional / Sensational`, or `Neutral / Informative`.
6. Compute weighted combined risk score:
   $$\text{combined} = 0.75 \times P(\text{Fake}) + 0.25 \times \text{clickbait\_score}$$
   - `High` if `combined >= 70.0`
   - `Medium` if `combined >= 45.0` **or** `clickbait_score >= 50` (safety floor for strong hoax cues)
   - `Low` otherwise

---

## 7. Methodology

1. **Requirement Analysis & Planning:** Defined a beginner-friendly, 100%-Python architecture combining a real multilingual Transformer, explainable analysis, SQLite storage, and a Streamlit UI.
2. **Environment Setup:** Verified Python `3.12.2`, detected Intel UHD Graphics (CPU-only PyTorch), created an isolated virtual environment outside OneDrive, and installed verified packages.
3. **Incremental Modular Backend:** Built and unit-tested `config`, `preprocessor`, `language_detector`, `predictor`, `analyzer`, `database`, and `pipeline` separately before connecting the UI.
4. **Web Interface Development:** Built `app.py` with Streamlit using `@st.cache_resource` for one-time model caching, `st.session_state` for persistent results across interactions, Plotly interactive charts, and demo sample shortcuts for viva presentations.
5. **Automated End-to-End Testing & Bug Fixing:** Ran `run_full_tests.py` covering edge cases, 12 multilingual samples, SQLite CRUD/cascade checks, and Streamlit `AppTest` click-through flows; fixed all identified issues and re-verified **33 / 33 passed**.
6. **Documentation & Viva Preparation:** Compiled final architecture diagrams, algorithm descriptions, honest limitations, and Q&A guide.

---

## 8. Experimental & Testing Results

### Overall Summary (`python run_full_tests.py`)

| Category | Passed | Total | Status |
| :--- | :---: | :---: | :---: |
| Validation & Edge Cases | 7 | 7 | PASS |
| Multilingual & Sample Inputs | 12 | 12 | PASS |
| SQLite Database Integrity | 7 | 7 | PASS |
| Streamlit UI Interactions | 7 | 7 | PASS |
| **Total** | **33** | **33** | **ALL PASSED** |

### Multilingual Sample Results

| Sample | Language | Prediction | Clickbait | Risk | Time |
| :--- | :--- | :---: | :---: | :---: | :---: |
| English — Credible | English | Real (99.2%) | 0 / 100 | Low | 2.86s |
| English — Fake / Clickbait | English | Fake (89.9%) | 95 / 100 | High | 2.88s |
| English — Neutral notice | English | Fake (63.6%)* | 0 / 100 | Medium | 2.60s |
| Hindi — Credible | Hindi | Real (99.9%) | 0 / 100 | Low | 3.09s |
| Hindi — Suspicious hoax | Hindi | Real (97.4%)* | 53 / 100 | Medium | 3.14s |
| Spanish — Credible | Spanish | Real (99.8%) | 0 / 100 | Low | 2.78s |
| Spanish — Clickbait hoax | Spanish | Fake (95.4%) | 91 / 100 | High | 2.65s |
| French — Credible | French | Real (99.9%) | 0 / 100 | Low | 2.84s |
| Tamil — Credible | Tamil | Real (99.9%) | 0 / 100 | Low | 2.60s |
| Malayalam — Credible | Malayalam | Real (99.8%) | 0 / 100 | Low | 2.90s |
| Hinglish — Code-mixed hoax | English (Auto) | Fake (99.9%) | 91 / 100 | High | 2.81s |
| Manual override (EN as Spanish) | Spanish (Manual) | Real (91.6%) | 0 / 100 | Low | 2.45s |

### Performance
- **Validation latency:** `< 0.01s`
- **Steady-state CPU inference latency:** **`2.45s – 3.14s`** per input after initial model load into RAM.
- **Database safety:** `contextlib.closing(...)` ensures zero file-lock errors on Windows; `ON DELETE CASCADE` verified to clean linked feedback rows automatically.

### Bugs Found & Fixed During Testing
1. **Non-text inputs (numbers/emojis only)** passed validation → fixed with Unicode letter check (`isalpha() >= 3`).
2. **History preview truncation** appended `"..."` to short texts → fixed to truncate only when `len > 95`.
3. **Raw HTML/Markdown in History inspect card** → switched to `st.text(...)` for safe literal rendering.
4. **Windows SQLite lock on file cleanup** → switched from `with conn:` to `with closing(get_connection(...)) as conn:`.
5. **Independent probability rounding (`100.1%`)** → fixed via `real_pct = round(100.0 - fake_pct, 1)`.

---

## 9. Limitations & Future Scope

### Current Limitations
- Evaluates **linguistic style and semantic cues**, not live internet fact-checking against breaking news.
- Zero-shot NLI has weaker performance on short regional WhatsApp hoaxes (e.g., Hindi sample flagged `Real`, though `analyzer.py` raised risk to `Medium`) and on everyday non-news announcements (e.g., library schedule notice).
- Inputs longer than **512 tokens** (~350–400 words) are truncated to fit the Transformer window.
- Code-mixed text (Hinglish/Tanglish in Latin letters), subtle satire, and calm-sounding fabricated stories remain challenging.
- URL detection checks link *presence*, not website trustworthiness.

### Future Enhancements
1. Fine-tune `XLM-RoBERTa` (`xlm-roberta-base`) or `mBERT` on labeled multilingual fake news datasets (including Indian regional languages) using Google Colab's free GPU and drop the saved model into `models/`.
2. Expand multilingual clickbait/urgency/credibility cue lists for Tamil, Malayalam, Telugu, Bengali, and Arabic.
3. Add **URL / domain reputation checking** and optional fact-check API integration (e.g., Google Fact Check Tools API).
4. Add **chunking / sliding window** support for articles longer than 512 tokens.
5. Add **OCR** to check fake-news screenshots or WhatsApp images.

---

## 10. Conclusion

The project successfully delivers a complete, modular, tested, and easy-to-demonstrate **Multilingual Fake News Detection and Misinformation Analysis System**. By combining a pretrained multilingual Transformer (`mDeBERTa-v3-base-mnli-xnli`) with explainable linguistic cues, risk scoring, SQLite history, and an interactive Streamlit dashboard — plus a ready drop-in upgrade path for fine-tuned models — it balances academic depth with practical usability.
