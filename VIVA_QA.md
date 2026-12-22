# Viva Questions & Answers Guide
## Transformer-Based Multilingual Fake News Detection and Misinformation Analysis System

Simple, confident answers you can study right before your final-year review.

---

### Section A: Project Basics

**1. What is the main objective of your project?**
My project detects whether a news headline, article, or forwarded message is likely **Real** or **Fake** across multiple languages. It also explains *why* the text looks suspicious (using misinformation indicators like clickbait words, urgency phrases, excessive punctuation, and missing sources) and stores all checks in a local SQLite database with an analytics dashboard.

**2. Why did you choose a "multilingual" system instead of English-only?**
Misinformation spreads heavily on social media and WhatsApp in regional languages like Hindi, Tamil, Malayalam, and Spanish — not just English. An English-only detector fails completely on non-English text, whereas a multilingual Transformer handles 100+ languages in a single model.

**3. What makes your project different from a simple keyword checker?**
A keyword checker only looks for fixed words and breaks when sentences are rephrased. My project combines a **Transformer AI model** (which understands full sentence meaning and context across languages) with an **explainable rule-based analyzer** (which highlights concrete warning cues).

**4. Who are the target users of this system?**
Everyday social media users verifying forwarded messages, students, journalists, and researchers who want a quick, transparent first-pass screening tool before trusting or sharing news.

---

### Section B: AI Model & Algorithms

**5. What is a Transformer model, in simple words?**
A Transformer is a deep learning architecture introduced in *"Attention Is All You Need"* (2017). Instead of reading a sentence word by word and forgetting earlier words, it uses **Self-Attention** to look at *all words at the same time* and understand how they relate to each other.

**6. Which exact model did you use, and why?**
I used **`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`** (MIT License). It is a multilingual DeBERTa-v3 Transformer pretrained on **100+ languages** and trained for Natural Language Inference (NLI) on MNLI + XNLI. It works out-of-the-box without requiring an expensive GPU or fragile custom training to demonstrate a working multilingual system.

**7. How does zero-shot NLI classification work in your app?**
For every input text, the model checks two statements (hypotheses):
1. *"This text is a credible and factual news report."* (**Real**)
2. *"This text is fake news, misinformation, or a hoax."* (**Fake**)

For each, it calculates `entailment logit − contradiction logit`, and passes both scores through **Softmax** to produce **Real %** and **Fake %** summing to exactly `100.0%`.

**8. Can your project use a fine-tuned model like XLM-RoBERTa or mBERT?**
Yes! I designed `modules/predictor.py` with **dual-mode support**. Right now it uses the pretrained zero-shot model. As soon as a fine-tuned `XLM-RoBERTa` or `mBERT` model (`config.json` + weights) is saved inside the `models/` folder, the application automatically switches to it without changing any UI code.

**9. What is tokenization, and why is SentencePiece installed?**
Computers cannot read text directly; they read numbers. A tokenizer splits sentences into small subword pieces and maps them to number IDs across multiple scripts (Latin, Devanagari, Tamil, Malayalam, etc.). `sentencepiece` is the subword tokenization library required by multilingual models like `mDeBERTa-v3` and `XLM-RoBERTa`.

**10. What does `MAX_TOKEN_LENGTH = 512` mean?**
Transformers have a fixed maximum input length. Any article longer than **512 tokens** (roughly 350–400 words) is automatically truncated so the model never crashes on long articles — which we verified in testing with a 650+ word article.

---

### Section C: Misinformation Analysis & Risk Scoring

**11. How do you explain *why* a message might be fake?**
In `modules/analyzer.py`, the system computes a **Clickbait & Style Score (0–100)** by checking:
- Sensational/clickbait phrases (e.g., *"shocking"*, *"miracle cure"*, Hindi *"चमत्कारी इलाज"*, Spanish *"cura milagrosa"*)
- Urgency/share-pressure phrases (e.g., *"share before deleted"*, *"forward immediately"*)
- Excessive `!` or `?` punctuation
- High ALL CAPS ratio *(checked only for cased languages like English/Spanish, NOT Hindi/Tamil/Malayalam)*
- Very short unverified claims (`< 12` words)
- Credibility cues like `"according to"`, `"official statement"`, or presence of URLs

**12. How is the final Risk Level (`Low`, `Medium`, `High`) calculated?**
It uses a weighted combination:
`combined_score = 0.75 * fake_probability + 0.25 * clickbait_score`
- `>= 70` → **High**
- `>= 45` (or `clickbait_score >= 50` safety floor) → **Medium**
- Otherwise → **Low**

**13. Why do you skip the ALL CAPS check for Hindi, Tamil, and Malayalam?**
Those scripts do not have uppercase and lowercase letters. Checking uppercase ratios on them would give unfair or meaningless results, so `config.py` maintains a `CASED_LANGUAGES` set.

**14. How does language detection work?**
Using the `langdetect` library with a fixed seed (`DetectorFactory.seed = 0`) so predictions are reproducible. Users can leave it on **Auto-Detect** or manually select a language; if the manual choice differs from auto-detection, the UI shows a helpful note.

---

### Section D: Tech Stack, Architecture & Database

**15. Why did you choose Streamlit instead of React or HTML/CSS/JS?**
Streamlit builds a complete, interactive, professional web interface directly in Python — ideal for AI/NLP projects because the model, backend, database, and UI all share one language, reducing complexity and avoiding multi-server deployment errors during the viva.

**16. Why did you use SQLite instead of MySQL or MongoDB?**
SQLite is built right into Python (`sqlite3`), requires zero server setup or passwords, stores data in one portable file (`data/fakenews.db`), and still supports real SQL queries, primary keys, and foreign keys (`ON DELETE CASCADE`).

**17. Explain your database tables.**
There are two related tables:
1. **`predictions`**: stores `id`, `news_text`, `detected_language`, `prediction_label`, `confidence_score`, `risk_level`, `clickbait_score`, `sentiment_label`, `analysis_notes`, `model_name`, and `created_at`.
2. **`user_feedback`**: linked to `predictions.id` via a foreign key with `ON DELETE CASCADE`; stores `user_agreed`, `correct_label`, `comment`, and `created_at`.

**18. Why did you store the virtual environment outside OneDrive?**
Because the project folder is inside OneDrive. A Python virtual environment contains thousands of tiny package files — putting it inside OneDrive slows down syncing and can cause file-lock errors, while keeping only the code and docs in OneDrive keeps them safely backed up.

**19. How do you make sure the AI model doesn't reload on every button click?**
In `app.py`, I use Streamlit's `@st.cache_resource` decorator together with a module-level singleton (`get_predictor()`) so the model loads **once** per session and stays in memory for fast ~2.5–3 second predictions.

---

### Section E: Testing, Bugs Fixed & Limitations

**20. How did you test your application?**
I wrote an automated test suite (`run_full_tests.py`) covering **33 checks** across 4 areas:
- Validation & edge cases (**7/7 passed**)
- Multilingual & diverse sample inputs (**12/12 passed**)
- SQLite CRUD, filters, stats & cascade delete (**7/7 passed**)
- Streamlit `AppTest` UI click-through flows (**7/7 passed**)

**21. What bugs did you find and fix during testing?**
1. **Numbers/emojis-only input** passed validation and returned `Fake (99.7%)` → added a Unicode `isalpha() >= 3` check.
2. **Windows SQLite file lock** (`PermissionError`) when cleaning test DB → wrapped connections with `contextlib.closing(...)`.
3. **Probability rounding** gave `100.1%` → changed to `real_pct = round(100.0 - fake_pct, 1)`.
4. **History preview & raw text safety** → fixed `"..."` truncation for short texts and switched the History inspect card to `st.text(...)` so raw `<script>`/Markdown renders literally.

**22. Does your system check live breaking news on the internet?**
No — that is an important honest limitation. It detects **linguistic and semantic patterns** associated with misinformation, not live real-world facts.

**23. What happened on your Hindi hoax sample test, and why?**
`langdetect` correctly identified Hindi (`100%`), and `analyzer.py` caught all 4 Hindi warning cues (`53/100`, tone: *Alarmist / Negative*), raising the risk to **Medium**. However, the zero-shot model predicted `Real (97.4%)` because it was trained on general NLI rather than regional Hindi fake news datasets. That proves why combining explainable analysis with the model — and fine-tuning on labeled regional data later — is valuable.

**24. How fast is your application on a normal laptop?**
Validation takes under **0.01 seconds**. After the initial model load into RAM, each prediction takes about **2.45 – 3.14 seconds** on a standard CPU (no GPU required).

**25. What are your planned future enhancements?**
1. Fine-tuning `XLM-RoBERTa` or `mBERT` on labeled multilingual fake news datasets (including Indian regional languages) in Google Colab.
2. Adding domain/source reputation checks and a Fact-Check API.
3. Supporting longer articles using sliding-window chunking beyond 512 tokens.
4. Adding OCR to analyze text inside forwarded fake-news screenshots.
