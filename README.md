# Transformer-Based Multilingual Fake News Detection and Misinformation Analysis System

Premium AI SaaS web application (**Misinformation Analysis System**) built completely in **Python** with **Streamlit**, **Hugging Face Transformers (`mDeBERTa-v3`)**, **PyTorch (CPU)**, **Plotly**, and **SQLite**.

## Project Structure

- `app.py` — Premium SaaS Streamlit interface (Login/Signup gate, Dashboard, Analyze & Verify, History, About Project)
- `config.py` — Official branding, auth/session settings, model configuration, language names, and misinformation cues
- `modules/` — Modular Python backend:
  - `auth.py` — Genuine user authentication (`scrypt` salted password hashing, expiring SHA-256 backend sessions, logout revocation)
  - `preprocessor.py` — Text cleaning, validation (including Unicode letter check), and text stats
  - `language_detector.py` — Automatic language detection (`langdetect`)
  - `translator.py` — Cross-lingual normalization & explanation translation (free MyMemory API, graceful offline fallback)
  - `claim_extractor.py` — Entities, abbreviations, dates/years, numbers, locations, temporal flags, and search query builder
  - `evidence_retriever.py` — Real public source retrieval (Wikipedia EN/native, Wikidata, Google News RSS, optional Google Fact Check Tools API)
  - `fact_verifier.py` — Independent evidence verification engine reusing `mDeBERTa-v3` NLI (`LIKELY TRUE`, `LIKELY FALSE`, `MISLEADING`, `UNVERIFIED`)
  - `predictor.py` — Dual-mode multilingual Transformer (`mDeBERTa-v3-base-mnli-xnli` or local fine-tuned model in `models/`)
  - `analyzer.py` — Explainable misinformation cues, tone label, and weighted risk level
  - `demo_samples.py` — 15 non-sports multilingual illustrative examples (health, politics, finance, scams, WhatsApp forwards, general news, public notices)
  - `database.py` — SQLite storage with safe non-destructive migrations, strict `user_id` ownership enforcement, and sequential per-user history numbering (`1, 2, 3...`)
  - `pipeline.py` — End-to-end `analyze_news()` coordinator keeping binary AI style prediction and 4-class evidence classification separate
- `models/` — Drop your own fine-tuned `XLM-RoBERTa`/`mBERT` model (`config.json` + weights) here to upgrade automatically
- `data/` — Local SQLite database (`fakenews.db`) created automatically on run
- `notebooks/` — Space for your Google Colab fine-tuning notebook
- `test_backend.py` — Quick command-line backend test
- `run_full_tests.py` — Complete automated test suite (33 checks across edge cases, multilingual samples, DB, and UI)
- `PROJECT_DOCUMENTATION.md` — Complete report documentation (architecture, modules, algorithms, methodology, results, limitations)
- `VIVA_QA.md` — 25 beginner-friendly viva questions & answers
- `activate_env.ps1` — Local shortcut to activate your virtual environment
- `run_app.ps1` — Local one-command launcher for the Streamlit web app
- `requirements.txt` — Python package list

## How to Run the Web App

Open PowerShell inside this folder and run:

```powershell
.\run_app.ps1
```

Then open `http://localhost:8501` in your browser (it usually opens automatically).

## How to Run the Automated Tests

```powershell
.\activate_env.ps1
python run_upgrade_tests.py
```

## Optional API Key Setup (Google Fact Check Tools API)

No API key is required for **Wikipedia**, **Wikidata**, **Google News RSS**, or basic **MyMemory** translation.
To also query **Google Fact Check Tools API** (PolitiFact, Snopes, AltNews, BoomLive, etc.):
1. Copy `.env.example` to `.env` (never commit `.env`!).
2. Add your free key from Google Cloud Console: `GOOGLE_FACT_CHECK_API_KEY=your_key_here`
3. For Streamlit Community Cloud, add it in **App Settings → Secrets**:
   ```toml
   GOOGLE_FACT_CHECK_API_KEY = "your_key_here"
   ```

*(Note: On Windows with OneDrive, keep the virtual environment outside OneDrive, e.g. `%USERPROFILE%\venvs\fakenews_venv`, so OneDrive does not slowly sync thousands of library files.)*
