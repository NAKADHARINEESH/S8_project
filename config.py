"""Central configuration settings for the Fake News Detection backend."""

from pathlib import Path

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
    # Spanish common cues
    "según", "informó", "comunicado oficial", "estudio publicado",
]
