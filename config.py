"""Central configuration settings for the Misinformation Analysis System."""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Official Project Identity & Branding
# ---------------------------------------------------------------------------
OFFICIAL_PROJECT_TITLE = (
    "Transformer-Based Multilingual Fake News Detection "
    "and Misinformation Analysis System"
)
APP_BRAND_NAME = "Misinformation Analysis System"
APP_TAGLINE = (
    "Enterprise-grade multilingual Transformer analysis paired with "
    "independent evidence-based verification."
)

# ---------------------------------------------------------------------------
# Authentication & Session Security Settings
# ---------------------------------------------------------------------------
SESSION_TTL_HOURS = int(os.environ.get("SESSION_TTL_HOURS", "12"))
MIN_PASSWORD_LENGTH = 8

# ---------------------------------------------------------------------------
# Project Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
DB_PATH = DATA_DIR / "fakenews.db"

# Make sure essential folders always exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# AI Model Settings
# ---------------------------------------------------------------------------
# Pretrained multilingual Transformer (supports 100+ languages).
# If you later save your own fine-tuned model files inside models/,
# predictor.py will automatically use your local model instead.
DEFAULT_MULTILINGUAL_MODEL = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"

# Hypotheses used in zero-shot NLI mode (when no local fine-tuned model exists)
ZERO_SHOT_REAL_HYPOTHESIS = "This text is a credible and factual news report."
ZERO_SHOT_FAKE_HYPOTHESIS = "This text is fake news, misinformation, or a hoax."

# Maximum tokens the Transformer model reads at once (standard limit is 512)
MAX_TOKEN_LENGTH = 512

# ---------------------------------------------------------------------------
# Fact Verification Engine Settings
# ---------------------------------------------------------------------------
# Optional API keys read ONLY from environment variables (never hardcoded!)
GOOGLE_FACT_CHECK_API_KEY = os.environ.get("GOOGLE_FACT_CHECK_API_KEY", "").strip()
MYMEMORY_EMAIL = os.environ.get("MYMEMORY_EMAIL", "").strip()

HTTP_USER_AGENT = "MultilingualFactCheckS8/2.0 (https://github.com/NAKADHARINEESH; academic-fact-verification)"
RETRIEVAL_TIMEOUT = 10  # seconds per API request
ENABLE_FACT_VERIFICATION_DEFAULT = True

# Four standard evidence-based verification verdicts
VERDICT_TRUE = "LIKELY TRUE"
VERDICT_FALSE = "LIKELY FALSE"
VERDICT_MISLEADING = "MISLEADING"
VERDICT_UNVERIFIED = "UNVERIFIED"

# Four user-facing combined classification categories
CLASS_REAL = "Real"
CLASS_FAKE = "Fake"
CLASS_MISLEADING = "Misleading"
CLASS_UNVERIFIED = "Unverified"

# Reputable domains used to assign source credibility tiers (domain suffix/match)
OFFICIAL_AND_FACTCHECK_DOMAINS = {
    "pib.gov.in", "gov.in", "nic.in", "who.int", "un.org", "unesco.org",
    "nasa.gov", "isro.gov.in", "rbi.org.in", "iplt20.com", "bcci.tv",
    "icc-cricket.com", "fifa.com", "olympics.com", "altnews.in",
    "boomlive.in", "factchecker.in", "snopes.com", "politifact.com",
    "factcheck.org", "fullfact.org", "vishvasnews.com", "newschecker.in",
    "tn.gov.in", "india.gov.in", "mohfw.gov.in", "cdc.gov",
}

REPUTABLE_NEWS_DOMAINS = {
    "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk", "thehindu.com",
    "indianexpress.com", "economictimes.indiatimes.com", "ndtv.com",
    "ndtvprofit.com", "hindustantimes.com", "timesofindia.indiatimes.com",
    "espncricinfo.com", "cricbuzz.com", "crictracker.com", "sportstar.thehindu.com",
    "thenewsminute.com", "livemint.com", "business-standard.com",
    "scroll.in", "indiatoday.in", "news18.com", "firstpost.com",
    "deccanherald.com", "telegraphindia.com", "nytimes.com",
    "theguardian.com", "washingtonpost.com", "aljazeera.com",
    "france24.com", "dw.com", "cnn.com", "cnbc.com", "forbes.com",
    "wikipedia.org", "wikidata.org", "britannica.com",
    "nature.com", "sciencemag.org", "thelancet.com",
    "dinamalar.com", "dailythanthi.com", "vikatan.com", "amarujala.com",
    "jagran.com", "bhaskar.com", "manoramaonline.com",
}

# General-purpose acronym/abbreviation expansions for claim normalization & search.
# (Strictly maps acronyms to full names — contains NO factual answers or outcomes.)
ABBREVIATION_EXPANSIONS = {
    # Cricket & IPL teams / tournaments
    "ipl": "Indian Premier League",
    "csk": "Chennai Super Kings",
    "mi": "Mumbai Indians",
    "rcb": "Royal Challengers Bengaluru",
    "pbks": "Punjab Kings",
    "kxip": "Kings XI Punjab",
    "kkr": "Kolkata Knight Riders",
    "srh": "Sunrisers Hyderabad",
    "dc": "Delhi Capitals",
    "dd": "Delhi Daredevils",
    "rr": "Rajasthan Royals",
    "gt": "Gujarat Titans",
    "lsg": "Lucknow Super Giants",
    "bcci": "Board of Control for Cricket in India",
    "icc": "International Cricket Council",
    "t20": "Twenty20",
    "odi": "One Day International",
    "wtc": "World Test Championship",
    # Other sports / organizations
    "fifa": "FIFA",
    "uefa": "UEFA",
    "nba": "National Basketball Association",
    "who": "World Health Organization",
    "un": "United Nations",
    "unesco": "UNESCO",
    "nasa": "NASA",
    "isro": "ISRO",
    "rbi": "Reserve Bank of India",
    "ugc": "University Grants Commission",
    "cbse": "Central Board of Secondary Education",
    "icse": "ICSE",
    "tn": "Tamil Nadu",
    "up": "Uttar Pradesh",
    "mp": "Madhya Pradesh",
    "ap": "Andhra Pradesh",
    "uk": "United Kingdom",
    "us": "United States",
    "usa": "United States",
    "pm": "Prime Minister",
    "cm": "Chief Minister",
}

# ---------------------------------------------------------------------------
# Input Validation Settings
# ---------------------------------------------------------------------------
MIN_TEXT_LENGTH = 15   # Minimum characters required to analyze
MIN_WORD_COUNT = 3     # Minimum words required to analyze

# ---------------------------------------------------------------------------
# Risk Level Thresholds (based on fake probability 0-100)
# ---------------------------------------------------------------------------
HIGH_RISK_THRESHOLD = 70.0
MEDIUM_RISK_THRESHOLD = 45.0

# ---------------------------------------------------------------------------
# Supported Language Names (ISO 639-1 code -> friendly English name)
# ---------------------------------------------------------------------------
LANGUAGE_NAMES = {
    "en": "English",
    "hi": "Hindi",
    "ta": "Tamil",
    "ml": "Malayalam",
    "te": "Telugu",
    "kn": "Kannada",
    "bn": "Bengali",
    "mr": "Marathi",
    "gu": "Gujarati",
    "pa": "Punjabi",
    "ur": "Urdu",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "pt": "Portuguese",
    "it": "Italian",
    "ru": "Russian",
    "ar": "Arabic",
    "zh-cn": "Chinese (Simplified)",
    "zh-tw": "Chinese (Traditional)",
    "ja": "Japanese",
    "ko": "Korean",
    "tr": "Turkish",
    "id": "Indonesian",
    "vi": "Vietnamese",
    "sw": "Swahili",
    "nl": "Dutch",
    "pl": "Polish",
}

# Languages that distinguish UPPERCASE vs lowercase letters.
# (Used so scripts like Hindi/Tamil/Arabic are not falsely flagged for casing.)
CASED_LANGUAGES = {
    "en", "es", "fr", "de", "pt", "it", "ru", "tr", "id", "vi", "sw", "nl", "pl"
}

# ---------------------------------------------------------------------------
# Misinformation Indicator Keyword Lists
# ---------------------------------------------------------------------------
CLICKBAIT_PHRASES = [
    # English
    "shocking", "unbelievable", "miracle cure", "100% cure", "doctors hate",
    "secret they hide", "mainstream media won't tell", "exposed", "must read",
    "you won't believe", "guaranteed", "free money", "secret formula",
    "conspiracy", "hoax", "big pharma", "fake media", "wake up",
    "gone viral", "mind blowing", "instant cure",
    # Hindi / Hinglish common cues
    "चौंक जाएंगे", "चमत्कारी इलाज", "सच जानिए", "वायरल सच", "100% पक्का",
    # Tamil common cues
    "அதிர்ச்சி", "அற்புத மருந்து", "நம்ப முடியாத",
    # Spanish common cues
    "impactante", "no lo podrás creer", "cura milagrosa", "secreto oculto",
]

URGENCY_PHRASES = [
    # English
    "share before deleted", "forward immediately", "forward to all",
    "forward this message", "share with everyone", "urgent alert",
    "breaking alert", "act now", "limited time", "delete soon",
    "send to 10", "must share", "spread the word", "before it is banned",
    "government hiding", "red alert",
    # Hindi / Hinglish common cues
    "तुरंत शेयर करें", "सभी को भेजें", "डिलीट होने से पहले",
    # Tamil common cues
    "உடனே பகிரவும்", "அனைவருக்கும் அனுப்பவும்",
    # Spanish common cues
    "comparte antes de que lo borren", "reenvía a todos", "urgente",
]

CREDIBILITY_PHRASES = [
    # English attribution / journalistic cues
    "according to", "reported by", "official statement", "press release",
    "study published", "researchers found", "ministry of", "spokesperson",
    "university", "reuters", "associated press", "bbc", "who reported",
    "peer-reviewed", "survey conducted", "data released", "confirmed by",
    # Hindi common cues
    "के अनुसार", "आधिकारिक बयान", "मंत्रालय", "रिपोर्ट के मुताबिक",
    # Tamil common cues
    "அதிகாரப்பூர்வ அறிவிப்பு", "அமைச்சகம்", "அறிக்கையின்படி",
    # Spanish common cues
    "según", "informó", "comunicado oficial", "estudio publicado",
]
