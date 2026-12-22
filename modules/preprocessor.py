"""Text cleaning, validation, and basic statistics helpers."""

import re
from typing import Dict, Tuple

from config import MIN_TEXT_LENGTH, MIN_WORD_COUNT

# Regex pattern to detect web links (http://, https://, www.)
URL_PATTERN = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
# Regex pattern to remove invisible control characters while keeping normal text
CONTROL_CHAR_PATTERN = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean_text(text: str) -> str:
    """Clean raw user input while keeping multilingual characters and punctuation.

    Args:
        text: Raw text pasted by the user.

    Returns:
        Cleaned single-spaced string safe to pass to the AI model.
    """
    if not isinstance(text, str):
        return ""

    # Remove hidden control characters
    cleaned = CONTROL_CHAR_PATTERN.sub(" ", text)
    # Collapse tabs, multiple newlines, and repeated spaces into one space
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def validate_text(text: str) -> Tuple[bool, str]:
    """Check whether cleaned text is long enough for fake news analysis.

    Args:
        text: Cleaned text string.

    Returns:
        Tuple of (is_valid, error_message). error_message is empty if valid.
    """
    if not text:
        return False, "Please enter a news headline, paragraph, or message to analyze."

    if len(text) < MIN_TEXT_LENGTH:
        return (
            False,
            f"Text is too short ({len(text)} characters). "
            f"Please enter at least {MIN_TEXT_LENGTH} characters.",
        )

    words = text.split()
    if len(words) < MIN_WORD_COUNT:
        return (
            False,
            f"Please enter at least {MIN_WORD_COUNT} words so the model has enough context.",
        )

    # Ensure the text contains actual letters (works across all scripts: Latin, Hindi, Tamil, etc.)
    letter_count = sum(1 for ch in text if ch.isalpha())
    if letter_count < 3:
        return (
            False,
            "Please enter readable news text (numbers, punctuation, or emojis alone cannot be analyzed).",
        )

    return True, ""


def extract_text_stats(text: str) -> Dict[str, object]:
    """Compute simple surface statistics used by the misinformation analyzer.

    Args:
        text: Cleaned news text.

    Returns:
        Dictionary containing counts of words, characters, punctuation, URLs,
        and uppercase-word ratio.
    """
    words = text.split()
    word_count = len(words)
    char_count = len(text)

    exclamation_count = text.count("!")
    question_count = text.count("?")
    urls = URL_PATTERN.findall(text)

    # Count words that are completely UPPERCASE (minimum 2 letters, ignoring URLs)
    text_no_urls = URL_PATTERN.sub("", text)
    alpha_words = [
        re.sub(r"[^A-Za-zÀ-ÖØ-öø-ÿ]", "", w)
        for w in text_no_urls.split()
    ]
    alpha_words = [w for w in alpha_words if len(w) >= 2]
    uppercase_words = [w for w in alpha_words if w.isupper()]

    uppercase_ratio = (
        round((len(uppercase_words) / len(alpha_words)) * 100, 1)
        if alpha_words
        else 0.0
    )

    return {
        "char_count": char_count,
        "word_count": word_count,
        "exclamation_count": exclamation_count,
        "question_count": question_count,
        "url_count": len(urls),
        "urls": urls,
        "uppercase_word_count": len(uppercase_words),
        "uppercase_ratio": uppercase_ratio,
    }
