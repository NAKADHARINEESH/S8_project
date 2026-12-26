"""Independent Evidence-Based Fact Verification Engine.

Works alongside the existing Transformer linguistic classifier to verify
factual claims against real, live public sources:
- Wikipedia MediaWiki API (English + native language)
- Wikidata API (structured facts)
- Google News RSS (live/recent announcements & reputable news)
- Google Fact Check Tools API (optional, via GOOGLE_FACT_CHECK_API_KEY env var)

Uses the already-loaded mDeBERTa-v3 NLI Transformer for premise-hypothesis
comparison (ZERO extra model RAM!) plus general-purpose outcome/conflict
detection. Never fabricates sources, URLs, or certainty.
"""

import re
from typing import Dict, List, Optional, Tuple

from config import (
    VERDICT_FALSE,
    VERDICT_MISLEADING,
    VERDICT_TRUE,
    VERDICT_UNVERIFIED,
)
from modules.claim_extractor import extract_claim_details
from modules.evidence_retriever import retrieve_evidence
from modules.predictor import get_predictor
from modules.translator import translate_from_english, translate_to_english

# Terms that signal decisive outcome sentences inside encyclopedia extracts
_OUTCOME_TERMS = {
    "defeated", "beat", "won", "winner", "winners", "champion", "champions",
    "championship", "runner-up", "runners-up", "final", "title", "trophy",
    "medal", "elected", "appointed", "declared", "announced", "confirmed",
    "closed", "cancelled", "canceled", "banned", "discovered", "launched",
}

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_YEAR_RE = re.compile(r"\b(1[89]\d{2}|20\d{2})\b")

# General match-outcome extraction patterns (NO hardcoded team names or years!)
_DEFEATED_PATTERN = re.compile(
    r"\b([A-Z][A-Za-z0-9&'.\-]*(?:\s+[A-Z][A-Za-z0-9&'.\-]*){0,5})\s+"
    r"(?:defeated|beat)\s+"
    r"(?:the\s+)?([A-Z][A-Za-z0-9&'.\-]*(?:\s+[A-Z][A-Za-z0-9&'.\-]*){0,5})"
    r"(?:\s+(?:by|in|at|on|to)\b[^.!?]{0,90}?(?:final|title|win|championship|cup|trophy|series|gold|medal|election))",
    re.IGNORECASE,
)

# Outcome words required before trusting a short news headline for a winner claim
_NEWS_OUTCOME_WORDS = {
    "won", "wins", "win", "winner", "winners", "defeated", "defeats", "beat",
    "beats", "champion", "champions", "victory", "lifted", "clinched", "crowned",
    "runner-up", "runners-up", "lost", "thrash", "thrashes", "beat", "maiden",
}

_WIKIDATA_WINNER_PATTERN = re.compile(
    r"The winner of (.+?) was ([^.]+)\.",
    re.IGNORECASE,
)

_LEADING_NOISE_PREFIXES = (
    "in the final", "in the match", "on ", "the ", "at ", "after ", "eventually ",
    "meanwhile ", "however ", "later ", "defending champions ",
)

_ENTITY_SYNONYMS = {
    "bangalore": "bengaluru",
    "bombay": "mumbai",
    "madras": "chennai",
    "calcutta": "kolkata",
}


def _norm_entity(text: str) -> str:
    """Normalize an entity string for clean fuzzy comparison."""
    t = re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())
    tokens = [_ENTITY_SYNONYMS.get(w, w) for w in t.split() if w not in ("the", "team", "club", "fc")]
    return " ".join(tokens).strip()


def _clean_extracted_entity(raw: str) -> str:
    """Remove leading date/clause prefixes and trailing prepositions from entity names."""
    s = raw.strip(" ,.;:!?\"'()")
    # Remove phrases before a comma like "On 24 May 2015, Mumbai Indians"
    if "," in s:
        s = s.split(",")[-1].strip()
    low = s.lower()
    for pref in (
        "defending champions ", "reigning champions ", "defending champion ",
        "reigning champion ", "title holders ", "former champions ",
        "in the final ", "in the ", "the ", "captain ",
    ):
        if low.startswith(pref):
            s = s[len(pref):].strip()
            low = s.lower()
    # Strip trailing prepositions like "Chennai Super Kings by" -> "Chennai Super Kings"
    s = re.sub(
        r"\s+(?:by|in|at|on|for|with|over|to|after|during|from|and)$",
        "",
        s,
        flags=re.IGNORECASE,
    ).strip(" ,.;:!?\"'()")
    return s


def _entities_match(a: str, b: str) -> bool:
    """Check whether two entity strings refer to the same team/person/org."""
    na = _norm_entity(a)
    nb = _norm_entity(b)
    if not na or not nb:
        return False
    if na == nb or na in nb or nb in na:
        return True
    ta = set(na.split())
    tb = set(nb.split())
    if not ta or not tb:
        return False
    overlap = len(ta & tb)
    # Require majority overlap (handles e.g. "Mumbai" vs "Mumbai Indians" safely)
    return overlap >= min(len(ta), len(tb)) and overlap / max(len(ta), len(tb)) >= 0.5


def _extract_outcome_from_sentence(sentence: str) -> Optional[Dict[str, str]]:
    """Extract winner (and optional runner-up) from a general evidence sentence."""
    mw = _WIKIDATA_WINNER_PATTERN.search(sentence)
    if mw:
        winner = _clean_extracted_entity(mw.group(2))
        if winner and len(winner.split()) <= 6:
            return {"winner": winner, "runner_up": "", "raw_sentence": sentence}

    md = _DEFEATED_PATTERN.search(sentence)
    if md:
        winner = _clean_extracted_entity(md.group(1))
        runner_up = _clean_extracted_entity(md.group(2))
        # Guard against capturing verbs/pronouns or overly long fragments
        if (
            winner
            and runner_up
            and 1 <= len(winner.split()) <= 5
            and 1 <= len(runner_up.split()) <= 5
            and not _entities_match(winner, runner_up)
            and winner.lower() not in ("it", "they", "he", "she", "who", "this", "that")
        ):
            return {"winner": winner, "runner_up": runner_up, "raw_sentence": sentence}

    return None


def _split_relevant_sentences(
    item: Dict[str, object],
    keywords: List[str],
    years: List[str],
    claimed_entities: List[str],
) -> List[str]:
    """Select the most claim-relevant sentences from a retrieved source item."""
    snippet = str(item.get("snippet") or "").strip()
    title = str(item.get("title") or "").strip()
    if not snippet:
        return []

    title_years = set(_YEAR_RE.findall(title))
    # Skip articles whose title explicitly references a DIFFERENT year than the claim
    if years and title_years and not (title_years & set(years)):
        return []

    # Keep only decisive outcome sentences for winner claims (prevents match-listing
    # headlines like "A vs B Final" from causing false NLI contradictions!)
    origin = str(item.get("origin_api") or "")
    sentences = _SENTENCE_SPLIT.split(snippet)
    # For short RSS headlines, keep full title
    if len(sentences) == 1 and len(snippet) <= 220:
        return [snippet]

    scored: List[Tuple[float, str]] = []
    for sent in sentences:
        s_clean = sent.strip()
        if len(s_clean) < 20:
            continue
        s_low = s_clean.lower()
        score = 0.0

        # Boost sentences mentioning target years (or inside a matching-year page)
        sent_years = set(_YEAR_RE.findall(s_low))
        if years:
            if sent_years & set(years):
                score += 4.0
            elif title_years & set(years):
                score += 1.5
            elif sent_years and not (sent_years & set(years)):
                score -= 3.0  # Mentioning a different season/year inside text

        # Skip non-decisive preview sentences like "was a match to determine the winner"
        if "to determine the winner" in s_low or "will determine the winner" in s_low:
            continue

        # Boost outcome keywords
        for term in _OUTCOME_TERMS:
            if term in s_low:
                score += 1.2

        # Boost claim keyword overlap
        for kw in keywords[:10]:
            if len(kw) >= 3 and kw in s_low:
                score += 0.9

        # Boost entity mentions
        for ent in claimed_entities[:6]:
            if len(ent) >= 3 and ent.lower() in s_low:
                score += 1.0

        if score > 0.5:
            scored.append((score, s_clean))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [s for _, s in scored[:2]]


def _is_relevant_live_news(
    item: Dict[str, object],
    claim_details: Dict[str, object],
) -> Tuple[bool, str]:
    """Strict gate for time-sensitive announcements (e.g. 'tomorrow', 'today').

    Prevents stale articles, school-only articles (when claim says colleges),
    or question headlines ('Are schools closed?') from falsely verifying claims.
    """
    title = str(item.get("title") or "")
    t_low = title.lower()
    age_days = item.get("age_days")

    # Reject question/speculative headlines
    if "?" in title or t_low.startswith(("are ", "will ", "is ", "can ", "should ")):
        return False, "Question/speculative headline does not confirm a claim."

    # For 'tomorrow'/'today'/'tonight', reject news older than 2 days
    temporal = set(claim_details.get("temporal_terms", []))
    if temporal & {"tomorrow", "today", "tonight", "this morning", "this evening", "just now"}:
        if age_days is None or age_days > 2:
            return False, "Article is too old for a live/tomorrow announcement."

    # Require location overlap if claim names locations
    locations = [loc.lower() for loc in claim_details.get("locations", [])]
    if locations and not any(loc in t_low for loc in locations):
        return False, "Does not mention the claimed location."

    # Require strong content keyword overlap (e.g. 'colleges' must match!)
    claim_kws = [
        kw for kw in claim_details.get("keywords", [])
        if kw not in {"tomorrow", "today", "tonight", "will", "all", "are"}
    ]
    if not claim_kws:
        return False, "Insufficient keywords."
    matched = [kw for kw in claim_kws if kw in t_low]
    if len(matched) < min(3, max(2, len(claim_kws) // 2 + 1)):
        return False, "Headline does not cover enough claim terms."

    # Strict check: if claim specifies 'college'/'colleges', reject headlines that only say 'school'
    if any(k in claim_kws for k in ("college", "colleges")):
        if not any(k in t_low for k in ("college", "colleges", "university", "universities", "educational institution")):
            return False, "Headline mentions schools rather than colleges."

    return True, ""


def _interpret_fact_check_rating(rating_text: str) -> str:
    """Map publisher fact-check rating strings to support / contradict / mixed."""
    r = (rating_text or "").lower()
    if any(w in r for w in ("false", "fake", "hoax", "pants on fire", "incorrect", "fabricated", "baseless", "debunked")):
        return "contradicting"
    if any(w in r for w in ("misleading", "partly", "partially", "half true", "mixed", "missing context", "out of context", "unproven", "exaggerated")):
        return "mixed"
    if any(w in r for w in ("true", "correct", "accurate", "verified", "mostly true")):
        return "supporting"
    return "neutral"


def _build_english_explanation(
    verdict: str,
    claim_details: Dict[str, object],
    correct_info: str,
    supporting: List[Dict[str, object]],
    contradicting: List[Dict[str, object]],
    mixed: List[Dict[str, object]],
    network_error: bool,
) -> str:
    """Write a clear, honest, human-readable verification explanation."""
    if network_error:
        return (
            "Could not reach external verification sources (network or API failure). "
            "No factual verdict could be established, so the claim is marked UNVERIFIED."
        )

    if verdict == VERDICT_FALSE:
        src = contradicting[0]["source_name"] if contradicting else "reliable sources"
        if correct_info:
            return (
                f"Reliable evidence from {src} directly contradicts this claim. "
                f"Verified information: {correct_info}"
            )
        return (
            f"Reliable evidence retrieved from {src} contradicts the submitted claim. "
            "Please review the contradicting evidence and source links below."
        )

    if verdict == VERDICT_TRUE:
        src = supporting[0]["source_name"] if supporting else "reliable sources"
        if correct_info:
            return f"Reliable evidence from {src} supports this claim. {correct_info}"
        return (
            f"Retrieved evidence from {src} consistently supports the factual claim. "
            "Review the supporting passages and source links below for details."
        )

    if verdict == VERDICT_MISLEADING:
        if supporting and contradicting:
            return (
                "Sources contain conflicting evidence: some evidence appears to support "
                "parts of the claim while other reliable evidence contradicts it. "
                "Review both sides carefully before sharing."
            )
        if correct_info:
            return (
                f"This claim appears misleading or partially inaccurate. "
                f"Context from reliable sources: {correct_info}"
            )
        return (
            "Fact-checkers or reliable evidence indicate the claim is partially true, "
            "exaggerated, or missing important context."
        )

    # UNVERIFIED
    if claim_details.get("is_time_sensitive"):
        return (
            "No recent, authoritative official announcement or reputable news report "
            "was found confirming or denying this time-sensitive claim. "
            "Verify directly with the relevant official website or local authority."
        )
    if mixed:
        return (
            "Only loosely related or inconclusive results were found — insufficient to "
            "reliably confirm or refute the claim."
        )
    return (
        "Sufficient reliable evidence was not found to confirm or contradict this claim. "
        "It is intentionally marked UNVERIFIED rather than guessing."
    )


def verify_claim(
    original_text: str,
    language_info: Dict[str, object],
    enable_translation: bool = True,
) -> Dict[str, object]:
    """Run the full independent Fact Verification Engine on a user claim.

    Steps:
        1. Translate/normalize non-English claim to English (preserving meaning).
        2. Extract entities, years, dates, numbers, locations, and relations.
        3. Retrieve real evidence from Wikipedia, Wikidata, Google News RSS,
           and (if configured) Google Fact Check Tools API.
        4. Filter sentences by relevance, year match, and time-sensitivity.
        5. Run structured outcome/conflict checks + mDeBERTa-v3 NLI verification.
        6. Classify into LIKELY TRUE / LIKELY FALSE / MISLEADING / UNVERIFIED.
        7. Translate explanation back into the user's language if non-English.
    """
    lang_code = str(language_info.get("code") or "en").lower()
    lang_name = str(language_info.get("name") or "English")

    # Step 1: Cross-lingual normalization
    translation_info = {
        "used": False,
        "provider": "none",
        "original_language": lang_name,
        "translated_claim": original_text,
        "status": "not_needed",
    }
    english_text = original_text

    if enable_translation and lang_code not in ("en", "unknown"):
        tr = translate_to_english(original_text, lang_code)
        if tr["ok"] and tr["translated_text"]:
            english_text = str(tr["translated_text"])
            translation_info.update({
                "used": True,
                "provider": tr["provider"],
                "translated_claim": english_text,
                "status": "ok",
            })
        else:
            translation_info.update({
                "used": False,
                "provider": tr["provider"],
                "status": f"fallback ({tr['error']})",
            })

    # Step 2: Claim extraction
    claim_details = extract_claim_details(english_text)
    normalized_claim = str(claim_details["normalized_text"])
    winner_claim = dict(claim_details.get("winner_claim") or {})
    years = list(claim_details.get("years", []))
    keywords = list(claim_details.get("keywords", []))
    entities = list(claim_details.get("entities", []))
    is_time_sensitive = bool(claim_details.get("is_time_sensitive"))

    # Step 3: Live multi-source evidence retrieval
    retrieval = retrieve_evidence(
        claim_details=claim_details,
        original_text=original_text,
        original_lang_code=lang_code,
    )
    raw_items = list(retrieval["items"])
    retrieval_status = dict(retrieval["status"])
    network_error = bool(retrieval["network_error"])

    # Step 4: Build candidate evidence passages (strict year & freshness gates!)
    candidates: List[Dict[str, object]] = []
    for item in raw_items:
        # Handle Fact-Check API items directly via publisher rating
        if item.get("origin_api") == "Google Fact Check API":
            fc_stance = _interpret_fact_check_rating(str(item.get("fact_check_rating", "")))
            candidates.append({
                "item": item,
                "passage": str(item.get("snippet") or item.get("title")),
                "preset_stance": fc_stance,
            })
            continue

        # Time-sensitive announcement gate
        if is_time_sensitive:
            ok_live, _reason = _is_relevant_live_news(item, claim_details)
            if not ok_live:
                continue
            candidates.append({
                "item": item,
                "passage": str(item.get("title") or item.get("snippet")),
                "preset_stance": None,
            })
            continue

        # Skip non-English Wikipedia passages from NLI (keep only as bonus source if needed)
        origin = str(item.get("origin_api") or "")
        if origin.startswith("Wikipedia API (") and "(en)" not in origin:
            continue

        passages = _split_relevant_sentences(item, keywords, years, entities)
        # Fallback for short Google News RSS items that pass relevance check
        if not passages and origin == "Google News RSS":
            t_low = str(item.get("title") or "").lower()
            t_years = set(_YEAR_RE.findall(t_low))
            if years and t_years and not (t_years & set(years)):
                continue
            # Never let a neutral fixture/schedule headline ("A vs B at Stadium")
            # falsely contradict or confirm a tournament winner claim!
            if winner_claim.get("relation") == "winner_of":
                if not any(re.search(rf"\b{re.escape(w)}\b", t_low) for w in _NEWS_OUTCOME_WORDS):
                    continue
            if sum(1 for kw in keywords[:8] if kw in t_low) >= 2:
                passages = [str(item.get("title"))]

        for p in passages:
            candidates.append({"item": item, "passage": p, "preset_stance": None})

    # Keep top candidates balanced across sources to stay fast on CPU (~2-4s)
    candidates = candidates[:8]

    # Step 5: Structured outcome extraction + mDeBERTa-v3 NLI inference
    nli_pairs = []
    nli_indices = []
    for idx, cand in enumerate(candidates):
        if cand["preset_stance"] is None:
            nli_pairs.append((cand["passage"], normalized_claim))
            nli_indices.append(idx)

    nli_results = []
    if nli_pairs:
        predictor = get_predictor()
        nli_results = predictor.infer_nli_batch(nli_pairs)

    nli_map: Dict[int, Dict[str, float]] = {}
    for pos, cand_idx in enumerate(nli_indices):
        if pos < len(nli_results):
            nli_map[cand_idx] = nli_results[pos]

    supporting: List[Dict[str, object]] = []
    contradicting: List[Dict[str, object]] = []
    mixed: List[Dict[str, object]] = []
    correct_info_candidates: List[Tuple[int, str]] = []  # (priority, text)

    claimed_winner = str(winner_claim.get("claimed_winner") or "")
    has_winner_relation = winner_claim.get("relation") == "winner_of" and bool(claimed_winner)

    for idx, cand in enumerate(candidates):
        item = cand["item"]
        passage = str(cand["passage"])
        preset = cand["preset_stance"]
        nli = nli_map.get(idx)
        cred_tier = str(item.get("credibility_tier") or "medium")
        source_type = str(item.get("source_type") or "News Source")

        stance = "neutral"
        stance_score = 0.0
        is_structured_match = False
        outcome = None

        # A. Fact-check organization explicit rating takes top precedence
        if preset in ("supporting", "contradicting", "mixed"):
            stance = preset
            stance_score = 0.90 if preset != "mixed" else 0.70

        # B. Structured victory/runner-up extraction (general-purpose, zero hardcoding!)
        if has_winner_relation and stance == "neutral":
            outcome = _extract_outcome_from_sentence(passage)
            if outcome:
                actual_winner = outcome["winner"]
                runner_up = outcome["runner_up"]
                # Verify passage refers to the same year when a year is claimed
                p_years = set(_YEAR_RE.findall(passage + " " + str(item.get("title", ""))))
                year_ok = (not years) or bool(p_years & set(years))
                if year_ok:
                    if _entities_match(claimed_winner, actual_winner):
                        stance = "supporting"
                        stance_score = 0.95
                        is_structured_match = True
                        if runner_up:
                            correct_info_candidates.append(
                                (10, f"{actual_winner} won (defeating {runner_up} in the final).")
                            )
                        else:
                            correct_info_candidates.append(
                                (8, f"{actual_winner} is confirmed as the winner.")
                            )
                    elif runner_up and _entities_match(claimed_winner, runner_up):
                        stance = "contradicting"
                        stance_score = 0.97
                        is_structured_match = True
                        correct_info_candidates.append(
                            (10, f"{actual_winner} won; {runner_up} were the runners-up.")
                        )
                    elif cred_tier == "high" and source_type == "Encyclopedia / Knowledge Base":
                        # High-trust encyclopedia/Wikidata names a different winner for exact same event/year
                        stance = "contradicting"
                        stance_score = 0.92
                        is_structured_match = True
                        if runner_up:
                            correct_info_candidates.append(
                                (9, f"{actual_winner} won (defeating {runner_up}).")
                            )
                        else:
                            correct_info_candidates.append(
                                (8, f"{actual_winner} was the winner.")
                            )

        # Never let a neutral fixture/description sentence ("A vs B Final at Stadium")
        # falsely contradict a winner claim via zero-shot NLI!
        if has_winner_relation and preset is None and outcome is None:
            p_low = passage.lower()
            if not any(re.search(rf"\b{re.escape(w)}\b", p_low) for w in _NEWS_OUTCOME_WORDS):
                continue

        # C. Transformer NLI comparison (works across ALL claim types!)
        if stance == "neutral" and nli:
            ent = float(nli["entailment"])
            con = float(nli["contradiction"])
            if con >= 0.72 and con > ent + 0.25:
                stance = "contradicting"
                stance_score = con
            elif ent >= 0.72 and ent > con + 0.25:
                stance = "supporting"
                stance_score = ent
            elif ent >= 0.55 and con >= 0.30:
                stance = "mixed"
                stance_score = 0.6

        ev_record = {
            "source_name": str(item.get("source_name") or "Unknown Source"),
            "source_type": source_type,
            "title": str(item.get("title") or ""),
            "snippet": passage,
            "url": str(item.get("url") or ""),
            "published_at": str(item.get("published_at") or ""),
            "credibility_tier": cred_tier,
            "origin_api": str(item.get("origin_api") or ""),
            "stance": stance,
            "stance_score": round(stance_score * 100, 1) if stance_score else None,
            "is_structured_match": is_structured_match,
            "nli_scores": (
                {k: round(v * 100, 1) for k, v in nli.items()} if nli else None
            ),
        }

        if stance == "supporting":
            supporting.append(ev_record)
        elif stance == "contradicting":
            contradicting.append(ev_record)
        elif stance == "mixed":
            mixed.append(ev_record)

    # Pick highest-priority factual correction / confirmation summary
    correct_info_en = ""
    if correct_info_candidates:
        correct_info_candidates.sort(key=lambda x: x[0], reverse=True)
        correct_info_en = correct_info_candidates[0][1]

    # Guard: if a high-trust structured winner/runner-up extraction already settled
    # a winner claim (e.g. Wikidata P1346 / Wikipedia 'X defeated Y in final'),
    # don't let noisy prose NLI sentences from descriptive paragraphs create a false conflict!
    has_structured_sup = any(ev.get("is_structured_match") for ev in supporting)
    has_structured_con = any(ev.get("is_structured_match") for ev in contradicting)
    if has_winner_relation and (has_structured_sup or has_structured_con):
        if has_structured_sup and not has_structured_con:
            contradicting = [
                ev for ev in contradicting
                if ev["origin_api"] == "Google Fact Check API"
            ]
        elif has_structured_con and not has_structured_sup:
            supporting = [
                ev for ev in supporting
                if ev["origin_api"] == "Google Fact Check API"
            ]

    # Guard: for general claims, if a direct Wikipedia/Wikidata page gives very strong
    # entailment (>= 95%), ignore pedantic wording differences from passages that mention
    # the same subject with NO negation words (e.g. "first people" vs "first person").
    _neg_words = re.compile(r"\b(not|never|no|false|incorrect|wrong|didn't|wasn't|were not|instead|actually|neither|nor|hoax|fake|debunked)\b", re.IGNORECASE)
    if supporting and contradicting:
        top_sup = max(supporting, key=lambda x: x["stance_score"] or 0.0)
        if (top_sup["stance_score"] or 0.0) >= 95.0 and top_sup["credibility_tier"] == "high":
            subject_key = _norm_entity(str(claim_details.get("subject") or ""))
            filtered_con = []
            for ev in contradicting:
                same_source_family = ev["source_name"] == top_sup["source_name"]
                has_neg = bool(_neg_words.search(str(ev["snippet"])))
                mentions_subject = bool(subject_key) and any(
                    tok in str(ev["snippet"]).lower() for tok in subject_key.split() if len(tok) >= 4
                )
                is_fact_check = ev["origin_api"] == "Google Fact Check API"
                # Drop only same-family non-negated paraphrasing differences (keep real conflicts!)
                if not is_fact_check and same_source_family and mentions_subject and not has_neg:
                    mixed.append(ev)
                    continue
                filtered_con.append(ev)
            contradicting = filtered_con

    # Step 6: Decide final independent evidence-based verdict
    def _weight(ev_list: List[Dict[str, object]]) -> float:
        total = 0.0
        for ev in ev_list:
            tier = ev["credibility_tier"]
            tier_w = 1.0 if tier == "high" else (0.65 if tier == "medium" else 0.15)
            total += tier_w * ((ev["stance_score"] or 50.0) / 100.0)
        return total

    sup_w = _weight(supporting)
    con_w = _weight(contradicting)
    high_sup = any(ev["credibility_tier"] == "high" for ev in supporting)
    high_con = any(ev["credibility_tier"] == "high" for ev in contradicting)
    med_sup_count = sum(1 for ev in supporting if ev["credibility_tier"] == "medium")
    med_con_count = sum(1 for ev in contradicting if ev["credibility_tier"] == "medium")

    if network_error and not (supporting or contradicting):
        verdict = VERDICT_UNVERIFIED
        ver_confidence: Optional[float] = None
        agreement = "insufficient"
    elif high_sup and high_con and min(sup_w, con_w) >= 0.75:
        verdict = VERDICT_MISLEADING
        ver_confidence = round(min(90.0, 55.0 + abs(sup_w - con_w) * 10.0), 1)
        agreement = "conflicting"
    elif con_w > sup_w and (high_con or (med_con_count >= 2 and con_w >= 1.2)):
        verdict = VERDICT_FALSE
        raw_c = max(ev["stance_score"] or 75.0 for ev in contradicting)
        # Mild boost when multiple sources agree
        ver_confidence = round(min(98.5, raw_c + (2.0 if len(contradicting) >= 2 else 0.0)), 1)
        agreement = "contradicting"
    elif sup_w > con_w and (high_sup or (med_sup_count >= 2 and sup_w >= 1.2)):
        verdict = VERDICT_TRUE
        raw_s = max(ev["stance_score"] or 75.0 for ev in supporting)
        ver_confidence = round(min(98.5, raw_s + (2.0 if len(supporting) >= 2 else 0.0)), 1)
        agreement = "supporting"
    elif mixed and not (supporting or contradicting):
        verdict = VERDICT_MISLEADING
        ver_confidence = 60.0
        agreement = "conflicting"
    else:
        verdict = VERDICT_UNVERIFIED
        ver_confidence = None  # Never invent a fake confidence score!
        agreement = "insufficient"

    explanation_en = _build_english_explanation(
        verdict=verdict,
        claim_details=claim_details,
        correct_info=correct_info_en,
        supporting=supporting,
        contradicting=contradicting,
        mixed=mixed,
        network_error=network_error,
    )

    # Step 7: Translate explanation & correction back into user's native language
    explanation_local = explanation_en
    correct_info_local = correct_info_en
    if enable_translation and lang_code not in ("en", "unknown"):
        tr_exp = translate_from_english(explanation_en, lang_code)
        if tr_exp["ok"] and tr_exp["translated_text"]:
            explanation_local = str(tr_exp["translated_text"])
        if correct_info_en:
            tr_ci = translate_from_english(correct_info_en, lang_code)
            if tr_ci["ok"] and tr_ci["translated_text"]:
                correct_info_local = str(tr_ci["translated_text"])

    # Deduplicate clickable sources (include native-language Wiki links if retrieved)
    sources: List[Dict[str, str]] = []
    seen_urls = set()
    for ev in contradicting + supporting + mixed:
        url = ev["url"]
        if url and url not in seen_urls:
            seen_urls.add(url)
            sources.append({
                "source_name": ev["source_name"],
                "source_type": ev["source_type"],
                "title": ev["title"],
                "url": url,
                "published_at": ev["published_at"],
                "stance": ev["stance"],
                "credibility_tier": ev["credibility_tier"],
            })

    # Attach native-language Wikipedia reference link when available (never used as fake verdict)
    for item in raw_items:
        origin = str(item.get("origin_api") or "")
        url = str(item.get("url") or "")
        if origin.startswith("Wikipedia API (") and "(en)" not in origin and url and url not in seen_urls:
            seen_urls.add(url)
            sources.append({
                "source_name": str(item.get("source_name")),
                "source_type": str(item.get("source_type")),
                "title": str(item.get("title")),
                "url": url,
                "published_at": "",
                "stance": "reference",
                "credibility_tier": "high",
            })

    return {
        "verdict": verdict,
        "verification_confidence": ver_confidence,
        "correct_information": correct_info_en,
        "correct_information_local": correct_info_local,
        "explanation": explanation_local,
        "explanation_en": explanation_en,
        "supporting_evidence": supporting,
        "contradicting_evidence": contradicting,
        "mixed_evidence": mixed,
        "sources": sources,
        "claim_analysis": claim_details,
        "translation_info": translation_info,
        "retrieval_status": retrieval_status,
        "evidence_agreement": agreement,
        "network_error": network_error,
    }
