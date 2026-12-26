"""End-to-end backend pipeline combining AI linguistic prediction,
misinformation style analysis, and independent evidence-based fact verification.
"""

from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

from config import (
    CASED_LANGUAGES,
    CLASS_FAKE,
    CLASS_MISLEADING,
    CLASS_REAL,
    CLASS_UNVERIFIED,
    DB_PATH,
    ENABLE_FACT_VERIFICATION_DEFAULT,
    LANGUAGE_NAMES,
    VERDICT_FALSE,
    VERDICT_MISLEADING,
    VERDICT_TRUE,
    VERDICT_UNVERIFIED,
)
from modules.analyzer import analyze_misinformation, calculate_risk_level
from modules.database import save_prediction
from modules.fact_verifier import verify_claim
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


def _combine_assessment(
    prediction: Dict[str, object],
    analysis: Dict[str, object],
    verification: Dict[str, object],
) -> Dict[str, object]:
    """Combine AI style prediction and Fact Verification while keeping them distinct.

    Design principles:
    - Binary Transformer confidence is NEVER presented as factual proof.
    - Four-class final classification (Real / Fake / Misleading / Unverified) is
      derived transparently from independent evidence verification.
    - When evidence is unavailable, classification stays Unverified rather than
      guessing from wording style alone.
    """
    ai_label = str(prediction["label"])
    ai_conf = float(prediction["confidence_score"])
    fake_prob = float(prediction["fake_probability"])
    clickbait = int(analysis["clickbait_score"])
    verdict = str(verification["verdict"])

    style_risk = calculate_risk_level(fake_probability=fake_prob, clickbait_score=clickbait)
    disagreement = False
    disagreement_note = ""

    if verdict == VERDICT_FALSE:
        final_classification = CLASS_FAKE
        combined_risk = "High"
        if ai_label == "Real":
            disagreement = True
            disagreement_note = (
                f"AI vs. Evidence Disagreement: The Transformer rated the wording as "
                f"Likely Real ({ai_conf:.1f}%), because it sounds neutral or well-formed — "
                f"however, independent evidence contradicts the factual claim. "
                f"Verified evidence takes priority over writing-style confidence."
            )
    elif verdict == VERDICT_MISLEADING:
        final_classification = CLASS_MISLEADING
        combined_risk = "High" if clickbait >= 60 else "Medium"
        if ai_label == "Real":
            disagreement = True
            disagreement_note = (
                f"AI vs. Evidence Disagreement: Writing style looked Likely Real ({ai_conf:.1f}%), "
                f"but retrieved evidence indicates the claim is misleading or conflicted."
            )
    elif verdict == VERDICT_TRUE:
        final_classification = CLASS_REAL
        combined_risk = "Medium" if clickbait >= 60 else "Low"
        if ai_label == "Fake":
            disagreement = True
            disagreement_note = (
                f"AI vs. Evidence Disagreement: The Transformer flagged the wording as "
                f"Likely Fake ({ai_conf:.1f}%), but reliable evidence supports the factual claim. "
                f"Wording style alone does not prove a claim is false."
            )
    else:
        final_classification = CLASS_UNVERIFIED
        combined_risk = style_risk

    return {
        "final_classification": final_classification,
        "final_verdict": verdict,
        "risk_level": combined_risk,
        "style_risk_level": style_risk,
        "ai_disagrees_with_evidence": disagreement,
        "disagreement_note": disagreement_note,
    }


def _build_disabled_verification(
    original_text: str, language_info: Dict[str, object]
) -> Dict[str, object]:
    """Return a clean UNVERIFIED structure when live verification is toggled off."""
    return {
        "verdict": VERDICT_UNVERIFIED,
        "verification_confidence": None,
        "correct_information": "",
        "correct_information_local": "",
        "explanation": (
            "External evidence verification was disabled for this check. "
            "Only Transformer linguistic analysis ran, so factual status remains UNVERIFIED."
        ),
        "explanation_en": (
            "External evidence verification was disabled for this check. "
            "Only Transformer linguistic analysis ran, so factual status remains UNVERIFIED."
        ),
        "supporting_evidence": [],
        "contradicting_evidence": [],
        "mixed_evidence": [],
        "sources": [],
        "claim_analysis": {
            "normalized_text": original_text,
            "entities": [],
            "years": [],
            "claim_type": "skipped",
        },
        "translation_info": {
            "used": False,
            "provider": "none",
            "original_language": str(language_info.get("name", "English")),
            "translated_claim": original_text,
            "status": "skipped",
        },
        "retrieval_status": {},
        "evidence_agreement": "insufficient",
        "network_error": False,
    }


def _build_analysis_summary(
    language_info: Dict[str, object],
    prediction: Dict[str, object],
    verification: Dict[str, object],
    combined: Dict[str, object],
) -> str:
    """Create a concise human-readable summary sentence for the results card."""
    cls = combined["final_classification"]
    lang_name = language_info.get("name", "Unknown")
    ai_label = prediction.get("label", "Unknown")
    ai_conf = prediction.get("confidence_score", 0.0)

    if cls == CLASS_REAL:
        return (
            f"Detected language: {lang_name}. Reliable evidence supports this claim "
            f"(AI linguistic check: Likely {ai_label}, {ai_conf:.1f}%)."
        )
    if cls == CLASS_FAKE:
        return (
            f"Detected language: {lang_name}. Reliable evidence contradicts this claim "
            f"(AI linguistic check: Likely {ai_label}, {ai_conf:.1f}%)."
        )
    if cls == CLASS_MISLEADING:
        return (
            f"Detected language: {lang_name}. Retrieved sources show mixed, partial, or "
            f"conflicting evidence (AI linguistic check: Likely {ai_label}, {ai_conf:.1f}%)."
        )
    return (
        f"Detected language: {lang_name}. Reliable evidence is unavailable to verify or "
        f"refute this claim, so it is classified as Unverified. AI linguistic check alone "
        f"rated wording as Likely {ai_label} ({ai_conf:.1f}%)."
    )


def analyze_news(
    raw_text: str,
    save_to_db: bool = True,
    db_path: Optional[Path] = None,
    selected_language: str = "Auto-Detect",
    enable_fact_verification: bool = ENABLE_FACT_VERIFICATION_DEFAULT,
    user_id: Optional[int] = None,
) -> Dict[str, object]:
    """Run the complete multilingual misinformation analysis & verification pipeline."""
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
    unsupported_warning = ""
    if language_info.get("code") == "unknown":
        unsupported_warning = (
            "The language could not be reliably detected. Results may be less accurate; "
            "consider selecting the language manually."
        )

    # Step 4: Transformer AI linguistic prediction (graceful error handling)
    try:
        predictor = get_predictor()
        prediction = predictor.predict(cleaned)
    except Exception as exc:
        return {
            "ok": False,
            "error": (
                "The multilingual Transformer model encountered an error while analyzing "
                f"this text. Please try again. Details: {exc}"
            ),
        }

    # Step 5: Misinformation style analysis
    analysis = analyze_misinformation(cleaned, language_info, stats)

    # Step 6: Independent evidence-based verification
    if enable_fact_verification:
        verification = verify_claim(
            original_text=cleaned,
            language_info=language_info,
            enable_translation=True,
        )
    else:
        verification = _build_disabled_verification(cleaned, language_info)

    # Step 7: Combine transparently (preserving separate AI vs Evidence results)
    combined = _combine_assessment(prediction, analysis, verification)
    final_classification = str(combined["final_classification"])
    risk_level = str(combined["risk_level"])
    summary = _build_analysis_summary(language_info, prediction, verification, combined)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    record_id = None

    claim_analysis = verification.get("claim_analysis") or {}
    trans_info = verification.get("translation_info") or {}
    claim_summary = (
        f"Type: {claim_analysis.get('claim_type', 'general')} | "
        f"Entities: {', '.join(claim_analysis.get('entities', [])[:5]) or 'None'} | "
        f"Years: {', '.join(claim_analysis.get('years', [])) or 'None'}"
    )
    translated_claim = (
        str(trans_info.get("translated_claim") or "") if trans_info.get("used") else ""
    )

    # Step 8: Persist record associated with authenticated user_id
    if save_to_db:
        record_id = save_prediction(
            user_id=user_id,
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
            final_classification=final_classification,
            verification_verdict=str(verification["verdict"]),
            verification_confidence=verification["verification_confidence"],
            correct_information=str(verification.get("correct_information") or ""),
            verification_explanation=str(verification.get("explanation") or ""),
            verification_sources=list(verification.get("sources") or []),
            claim_summary=claim_summary,
            translated_claim=translated_claim,
            db_path=target_db,
        )

    return {
        "ok": True,
        "id": record_id,
        "user_id": user_id,
        "cleaned_text": cleaned,
        "language": language_info,
        "language_warning": unsupported_warning,
        "prediction": prediction,
        "analysis": analysis,
        "fact_verification": verification,
        "combined": combined,
        "final_classification": final_classification,
        "analysis_summary": summary,
        "risk_level": risk_level,
        "stats": stats,
        "created_at": timestamp,
    }
