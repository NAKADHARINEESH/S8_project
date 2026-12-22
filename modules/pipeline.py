"""End-to-end backend pipeline combining all detection & analysis modules."""

from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

from config import CASED_LANGUAGES, DB_PATH, LANGUAGE_NAMES
from modules.analyzer import analyze_misinformation, calculate_risk_level
from modules.database import save_prediction
from modules.language_detector import detect_language
from modules.predictor import get_predictor
from modules.preprocessor import clean_text, extract_text_stats, validate_text

# Reverse lookup: friendly name ("Hindi") -> ISO code ("hi")
LANGUAGE_NAME_TO_CODE = {name: code for code, name in LANGUAGE_NAMES.items()}


def _resolve_language(cleaned_text: str, selected_language: str) -> Dict[str, object]:
    """Use auto-detection or honor the user's manual language choice."""
    detected = detect_language(cleaned_text)
    if not selected_language or selected_language == "Auto-Detect":
        info = dict(detected)
        info["selection_mode"] = "Auto-Detected"
        return info

    code = LANGUAGE_NAME_TO_CODE.get(selected_language, str(detected["code"]))
    return {
        "code": code,
        "name": selected_language,
        "confidence": 100.0,
        "is_cased": code in CASED_LANGUAGES,
        "selection_mode": "Manual",
        "auto_detected_name": str(detected["name"]),
    }


def analyze_news(
    raw_text: str,
    save_to_db: bool = True,
    db_path: Optional[Path] = None,
    selected_language: str = "Auto-Detect",
) -> Dict[str, object]:
    """Run the full multilingual fake news detection pipeline on raw user text.

    Steps:
        1. Clean and validate the input text.
        2. Compute surface text statistics (words, caps, punctuation, links).
        3. Detect or apply the selected language of the text.
        4. Run the multilingual Transformer model (Real vs Fake + confidence).
        5. Run explainable misinformation analysis (clues, tone, risk level).
        6. Optionally save the result to SQLite.

    Args:
        raw_text: News headline, paragraph, or forwarded message.
        save_to_db: Whether to save the result to SQLite (default True).
        db_path: Custom SQLite file path (optional, useful for testing).
        selected_language: "Auto-Detect" or a friendly name like "Hindi".

    Returns:
        Result dictionary with 'ok': True and full analysis details,
        or 'ok': False with a friendly 'error' message if validation fails.
    """
    target_db = Path(db_path) if db_path else DB_PATH

    # Step 1: Clean & validate
    cleaned = clean_text(raw_text)
    is_valid, error_message = validate_text(cleaned)
    if not is_valid:
        return {"ok": False, "error": error_message}

    # Step 2: Surface text stats
    stats = extract_text_stats(cleaned)

    # Step 3: Language detection / manual override
    language_info = _resolve_language(cleaned, selected_language)

    # Step 4: Transformer AI prediction
    predictor = get_predictor()
    prediction = predictor.predict(cleaned)

    # Step 5: Misinformation analysis + combined risk level
    analysis = analyze_misinformation(cleaned, language_info, stats)
    risk_level = calculate_risk_level(
        fake_probability=float(prediction["fake_probability"]),
        clickbait_score=int(analysis["clickbait_score"]),
    )

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    record_id = None

    # Step 6: Save result to database
    if save_to_db:
        record_id = save_prediction(
            news_text=cleaned,
            detected_language=str(language_info["name"]),
            prediction_label=str(prediction["label"]),
            confidence_score=float(prediction["confidence_score"]),
            risk_level=risk_level,
            clickbait_score=int(analysis["clickbait_score"]),
            sentiment_label=str(analysis["sentiment_label"]),
            analysis_notes=list(analysis["notes"]),
            model_name=str(prediction["model_name"]),
            created_at=timestamp,
            db_path=target_db,
        )

    return {
        "ok": True,
        "id": record_id,
        "cleaned_text": cleaned,
        "language": language_info,
        "prediction": prediction,
        "analysis": analysis,
        "risk_level": risk_level,
        "stats": stats,
        "created_at": timestamp,
    }
