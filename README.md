# Transformer-Based Multilingual Fake News Detection and Misinformation Analysis System

A simple, functional final-year CSE project built completely in **Python** with **Streamlit**, **Hugging Face Transformers**, **PyTorch (CPU)**, **Plotly**, and **SQLite**.

## Project Structure

- `app.py` — Streamlit web interface (Analyze News, History, Dashboard, About tabs + demo samples)
- `config.py` — Central settings, model configuration, language names, and misinformation keyword lists
- `modules/` — Modular Python backend:
  - `preprocessor.py` — Text cleaning, validation (including Unicode letter check), and text stats
  - `language_detector.py` — Automatic language detection (`langdetect`)
  - `predictor.py` — Dual-mode multilingual Transformer (`mDeBERTa-v3-base-mnli-xnli` or local fine-tuned model in `models/`)
  - `analyzer.py` — Explainable misinformation cues, tone label, and weighted risk level
  - `database.py` — SQLite storage (`predictions` & `user_feedback` tables with cascade delete)
  - `pipeline.py` — End-to-end `analyze_news()` coordinator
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
python run_full_tests.py
```

*(Note: On Windows with OneDrive, keep the virtual environment outside OneDrive, e.g. `%USERPROFILE%\venvs\fakenews_venv`, so OneDrive does not slowly sync thousands of library files.)*
