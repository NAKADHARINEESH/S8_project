"""Cross-lingual claim translation helper using the free MyMemory API.

Used to normalize non-English claims (e.g., Tamil, Hindi, Spanish) to English
for cross-lingual evidence search while preserving original meaning, and to
translate final verification explanations back into the user's language.

Gracefully degrades if offline or rate-limited — never crashes the pipeline.
"""

from functools import lru_cache
from typing import Dict

import requests

from config import HTTP_USER_AGENT, MYMEMORY_EMAIL, RETRIEVAL_TIMEOUT

MYMEMORY_ENDPOINT = "https://api.mymemory.translated.net/get"

# Map langdetect codes to MyMemory-compatible codes
_LANG_CODE_MAP = {
    "zh-cn": "zh-CN",
    "zh-tw": "zh-TW",
}


def _normalize_code(code: str) -> str:
    low = (code or "").strip().lower()
    return _LANG_CODE_MAP.get(low, low)


@lru_cache(maxsize=128)
def _cached_translate(text: str, source_code: str, target_code: str) -> Dict[str, object]:
    """Call MyMemory GET endpoint with an in-memory LRU cache."""
    params = {
        "q": text[:480],  # MyMemory free tier handles ~500 chars reliably per request
        "langpair": f"{source_code}|{target_code}",
    }
    if MYMEMORY_EMAIL:
        params["de"] = MYMEMORY_EMAIL

    try:
        resp = requests.get(
            MYMEMORY_ENDPOINT,
            params=params,
            headers={"User-Agent": HTTP_USER_AGENT},
            timeout=RETRIEVAL_TIMEOUT,
        )
        if resp.status_code != 200:
            return {
                "ok": False,
                "translated_text": text,
                "provider": "MyMemory",
                "error": f"HTTP {resp.status_code}",
            }

        data = resp.json()
        translated = (data.get("responseData") or {}).get("translatedText", "")
        status_code = data.get("responseStatus", 200)

        if not translated or str(status_code) not in ("200", "201"):
            return {
                "ok": False,
                "translated_text": text,
                "provider": "MyMemory",
                "error": str(data.get("responseDetails") or "Translation unavailable"),
            }

        # Guard against MyMemory returning an error banner inside translatedText
        if "MYMEMORY WARNING" in translated.upper():
            return {
                "ok": False,
                "translated_text": text,
                "provider": "MyMemory",
                "error": "Free translation daily limit reached",
            }

        return {
            "ok": True,
            "translated_text": translated.strip(),
            "provider": "MyMemory",
            "error": "",
        }
    except requests.RequestException as exc:
        return {
            "ok": False,
            "translated_text": text,
            "provider": "MyMemory",
            "error": f"Network error: {exc}",
        }
    except Exception as exc:
        return {
            "ok": False,
            "translated_text": text,
            "provider": "MyMemory",
            "error": str(exc),
        }


def translate_text(text: str, source_lang_code: str, target_lang_code: str) -> Dict[str, object]:
    """Translate text between two ISO language codes with safe fallback."""
    cleaned = (text or "").strip()
    src = _normalize_code(source_lang_code)
    tgt = _normalize_code(target_lang_code)

    if not cleaned:
        return {"ok": False, "translated_text": "", "provider": "none", "error": "Empty text"}

    if not src or src == "unknown" or src == tgt:
        return {
            "ok": True,
            "translated_text": cleaned,
            "provider": "none",
            "error": "",
        }

    return _cached_translate(cleaned, src, tgt)


def translate_to_english(text: str, source_lang_code: str) -> Dict[str, object]:
    """Normalize non-English text to English for evidence retrieval."""
    return translate_text(text, source_lang_code, "en")


def translate_from_english(text: str, target_lang_code: str) -> Dict[str, object]:
    """Translate an English explanation back into the user's detected language."""
    return translate_text(text, "en", target_lang_code)
