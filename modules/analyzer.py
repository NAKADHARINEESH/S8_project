"""Explainable misinformation analysis module.

Provides human-readable clues explaining *why* a piece of text might look
suspicious or credible, complementing the Transformer AI prediction.
"""

from typing import Dict, List

from config import (
    CLICKBAIT_PHRASES,
    CREDIBILITY_PHRASES,
    HIGH_RISK_THRESHOLD,
    MEDIUM_RISK_THRESHOLD,
    URGENCY_PHRASES,
)


def _find_matching_phrases(text_lower: str, phrase_list: List[str]) -> List[str]:
    """Return all phrases from phrase_list found inside text_lower."""
    return [phrase for phrase in phrase_list if phrase.lower() in text_lower]


def analyze_misinformation(
    text: str,
    language_info: Dict[str, object],
    stats: Dict[str, object],
) -> Dict[str, object]:
    """Analyze text style and linguistic clues commonly linked to misinformation.

    Args:
        text: Cleaned news text.
        language_info: Output dict from detect_language().
        stats: Output dict from extract_text_stats().

    Returns:
        Dictionary containing clickbait_score (0-100), sentiment_label,
        matched keyword lists, and plain-English explanation notes.
    """
    text_lower = text.lower()
    notes: List[str] = []
    score = 0

    # 1. Sensational / clickbait keywords
    clickbait_hits = _find_matching_phrases(text_lower, CLICKBAIT_PHRASES)
    if clickbait_hits:
        score += min(40, len(clickbait_hits) * 18)
        notes.append(
            f"Contains sensational/clickbait wording: {', '.join(clickbait_hits[:4])}."
        )

    # 2. Urgency / forward-pressure phrases
    urgency_hits = _find_matching_phrases(text_lower, URGENCY_PHRASES)
    if urgency_hits:
        score += min(35, len(urgency_hits) * 20)
        notes.append(
            f"Uses urgency or share-pressure phrases: {', '.join(urgency_hits[:4])}."
        )

    # 3. Excessive punctuation (! or ?)
    excl = int(stats["exclamation_count"])
    ques = int(stats["question_count"])
    if excl >= 2:
        score += min(20, excl * 6)
        notes.append(f"Heavy use of exclamation marks ({excl}) suggests emotional tone.")
    if ques >= 3:
        score += 10
        notes.append(f"Repeated question marks ({ques}) resemble clickbait phrasing.")

    # 4. ALL CAPS words (checked only for cased languages like English/Spanish)
    caps_ratio = float(stats["uppercase_ratio"])
    if language_info.get("is_cased") and caps_ratio >= 20.0:
        score += 20 if caps_ratio >= 40.0 else 12
        notes.append(
            f"High proportion of ALL CAPS words ({caps_ratio}%), often used for alarm."
        )

    # 5. Short unverified-style claim check
    word_count = int(stats["word_count"])
    if word_count < 12:
        score += 8
        notes.append(
            "Very short message; limited context makes claims harder to verify."
        )

    # 6. Credibility cues (urls / source attribution reduce suspicion score slightly)
    credibility_hits = _find_matching_phrases(text_lower, CREDIBILITY_PHRASES)
    url_count = int(stats["url_count"])
    if credibility_hits:
        score -= min(18, len(credibility_hits) * 8)
        notes.append(
            f"Includes source/attribution cues: {', '.join(credibility_hits[:3])}."
        )
    if url_count > 0:
        score -= 5
        notes.append(
            f"Contains {url_count} link(s); verify that the linked website is trustworthy."
        )
    elif not credibility_hits:
        notes.append("No source attribution or reference link detected.")

    # Clamp score neatly between 0 and 100
    clickbait_score = max(0, min(100, int(score)))

    # Determine simple tone / sentiment label
    if urgency_hits or excl >= 2 or caps_ratio >= 30.0:
        sentiment_label = "Alarmist / Negative"
    elif clickbait_hits:
        sentiment_label = "Promotional / Sensational"
    else:
        sentiment_label = "Neutral / Informative"

    if not notes:
        notes.append("Writing style appears calm and neutral with no major red flags.")

    return {
        "clickbait_score": clickbait_score,
        "sentiment_label": sentiment_label,
        "clickbait_matches": clickbait_hits,
        "urgency_matches": urgency_hits,
        "credibility_matches": credibility_hits,
        "notes": notes,
    }


def calculate_risk_level(
    fake_probability: float,
    clickbait_score: int,
) -> str:
    """Combine AI fake probability and style score into Low, Medium, or High risk.

    Args:
        fake_probability: Transformer probability (0-100) that news is Fake.
        clickbait_score: Rule-based misinformation cue score (0-100).

    Returns:
        'High', 'Medium', or 'Low'.
    """
    # Weighted risk score: AI model counts for 75%, style indicators count for 25%
    combined_score = (0.75 * fake_probability) + (0.25 * clickbait_score)

    if combined_score >= HIGH_RISK_THRESHOLD:
        return "High"
    # Even if AI predicts Real, strong clickbait/share-pressure cues warrant caution
    if combined_score >= MEDIUM_RISK_THRESHOLD or clickbait_score >= 50:
        return "Medium"
    return "Low"
