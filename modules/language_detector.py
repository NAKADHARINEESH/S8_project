"""Language detection module using langdetect."""

from typing import Dict

from langdetect import DetectorFactory, detect_langs
from langdetect.lang_detect_exception import LangDetectException

from config import CASED_LANGUAGES, LANGUAGE_NAMES

# Fix random seed so language detection returns consistent results every time
DetectorFactory.seed = 0


def detect_language(text: str) -> Dict[str, object]:
    """Detect the primary language of a news text.

    Args:
        text: Cleaned text string.

    Returns:
        Dictionary with ISO code, friendly language name, confidence (0-100),
        and whether the language uses uppercase/lowercase letters.
    """
    try:
        candidates = detect_langs(text)
        if not candidates:
            raise LangDetectException(0, "No language detected")

        top = candidates[0]
        code = top.lang.lower()
        name = LANGUAGE_NAMES.get(code, code.upper())
        confidence = round(top.prob * 100, 1)

        return {
            "code": code,
            "name": name,
            "confidence": confidence,
            "is_cased": code in CASED_LANGUAGES,
        }

    except LangDetectException:
        # Fallback when input has mostly numbers, emojis, or unrecognized symbols
        return {
            "code": "unknown",
            "name": "Unknown",
            "confidence": 0.0,
            "is_cased": False,
        }
