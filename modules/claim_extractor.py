"""General-purpose factual claim extraction & query builder.

Extracts entities, years/dates, numbers, temporal sensitivity (e.g. 'tomorrow',
'today'), locations, claim type, and normalized search queries from user text
without hardcoding any factual answers.
"""

import re
from typing import Dict, List, Set, Tuple

from config import ABBREVIATION_EXPANSIONS

# Words that rarely help distinguish a search query
_STOPWORDS: Set[str] = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "by", "with", "from", "as",
    "and", "or", "but", "if", "that", "this", "these", "those", "it",
    "its", "his", "her", "their", "our", "your", "has", "have", "had",
    "will", "would", "can", "could", "should", "may", "might", "shall",
    "all", "some", "any", "no", "not", "also", "very", "just", "only",
    "according", "said", "says", "reported", "news", "headline", "true",
    "false", "fact", "actually", "really", "there", "here", "into",
}

_TIME_SENSITIVE_PATTERNS = [
    r"\btomorrow\b",
    r"\btoday\b",
    r"\btonight\b",
    r"\bthis morning\b",
    r"\bthis evening\b",
    r"\bthis afternoon\b",
    r"\bjust now\b",
    r"\bright now\b",
    r"\bnext week\b",
    r"\bthis week\b",
    r"\byesterday\b",
    r"\bbreaking\b",
]

_ANNOUNCEMENT_KEYWORDS = {
    "closed", "holiday", "holidays", "reopen", "cancelled", "canceled",
    "postponed", "announced", "declared", "suspended", "curfew", "lockdown",
    "banned", "ban", "exam", "exams", "schools", "colleges", "universities",
    "offices", "strike", "shutdown", "alert", "warning", "circular", "order",
}

_SPORTS_KEYWORDS = {
    "ipl", "indian premier league", "winner", "winners", "won", "title",
    "champion", "champions", "championship", "final", "defeated", "beat",
    "runner-up", "runners-up", "cup", "world cup", "trophy", "tournament",
    "league", "medal", "olympics", "match", "season", "series", "fifa",
    "icc", "nba", "uefa", "premier league", "la liga", "wimbledon",
}

_SCIENCE_HEALTH_KEYWORDS = {
    "cure", "vaccine", "vaccination", "virus", "disease", "cancer",
    "diabetes", "medicine", "doctor", "doctors", "hospital", "health",
    "who", "study", "research", "scientists", "nasa", "isro", "planet",
    "earth", "moon", "mars", "climate", "energy", "water", "vitamin",
}

_POLITICAL_GOV_KEYWORDS = {
    "president", "prime minister", "chief minister", "minister", "government",
    "ministry", "parliament", "election", "elections", "policy", "law",
    "bill", "act", "supreme court", "court", "rbi", "tax", "budget",
    "scheme", "subsidy", "citizen", "voting", "vote",
}

_KNOWN_LOCATIONS = [
    "India", "Tamil Nadu", "Chennai", "Mumbai", "Delhi", "Bengaluru",
    "Bangalore", "Kolkata", "Hyderabad", "Pune", "Kerala", "Karnataka",
    "Maharashtra", "Uttar Pradesh", "Gujarat", "Rajasthan", "Bihar",
    "West Bengal", "Telangana", "Andhra Pradesh", "Punjab", "Haryana",
    "United States", "United Kingdom", "China", "Russia", "Pakistan",
    "Japan", "France", "Germany", "Australia", "Canada", "Spain", "Italy",
    "England", "London", "Washington", "New York", "Paris", "Tokyo",
]

_YEAR_PATTERN = re.compile(r"\b(1[89]\d{2}|20\d{2})\b")
_DATE_PATTERN = re.compile(
    r"\b(?:\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{2,4}"
    r"|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{2,4}"
    r"|\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b",
    re.IGNORECASE,
)
_NUMBER_PATTERN = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
_URL_PATTERN = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)


def expand_abbreviations(text: str) -> Tuple[str, List[str]]:
    """Expand common standalone abbreviations into full names for better matching.

    Example: "2015 IPL winner is CSK" ->
             "2015 Indian Premier League winner is Chennai Super Kings"
    """
    expansions_used: List[str] = []

    def _replace(match: re.Match) -> str:
        token = match.group(0)
        key = token.lower()
        # Only expand uppercase tokens or well-known unambiguous lowercase acronyms
        ambiguous_short = {"us", "in", "it", "is", "no", "up", "pm", "am", "or", "ap", "mp", "dc", "dd", "mi", "rr", "gt"}
        if key in ambiguous_short and not token.isupper():
            return token
        full = ABBREVIATION_EXPANSIONS.get(key)
        if full and full.lower() != key:
            expansions_used.append(f"{token} -> {full}")
            return full
        return token

    expanded = re.sub(r"\b[A-Za-z][A-Za-z0-9]{1,5}\b", _replace, text)
    return expanded, expansions_used


def _extract_entities(original_text: str, normalized_text: str) -> List[str]:
    """Extract proper-noun phrases, expanded acronyms, and known locations."""
    entities: List[str] = []
    seen: Set[str] = set()

    def _add(val: str) -> None:
        clean = val.strip(" .,;:!?\"'()")
        if len(clean) < 2:
            return
        low = clean.lower()
        if low in _STOPWORDS or low in seen:
            return
        seen.add(low)
        entities.append(clean)

    # First capture expanded full names from normalized text matching known abbreviations
    for full_name in ABBREVIATION_EXPANSIONS.values():
        if re.search(rf"\b{re.escape(full_name)}\b", normalized_text, re.IGNORECASE):
            _add(full_name)

    # Capture known locations
    for loc in _KNOWN_LOCATIONS:
        if re.search(rf"\b{re.escape(loc)}\b", normalized_text, re.IGNORECASE):
            _add(loc)

    # Capture multi-word capitalized sequences (e.g., "Mumbai Indians", "Eden Gardens")
    for match in re.findall(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b", normalized_text):
        if match.lower() not in _STOPWORDS and match.lower() not in {
            "tomorrow", "today", "yesterday", "monday", "tuesday", "wednesday",
            "thursday", "friday", "saturday", "sunday",
        }:
            _add(match)

    # Capture uppercase acronyms from original text (e.g., CSK, RCB, IPL)
    for acr in re.findall(r"\b[A-Z]{2,6}\b", original_text):
        _add(acr)

    return entities[:12]


def _detect_winner_claim(normalized_text: str) -> Dict[str, str]:
    """Detect general '<event> winner is <entity>' or '<entity> won <event>' claims.

    Works for ANY tournament, election, award, or competition — never hardcoded!
    """
    text = normalized_text.strip().rstrip(".!?")

    # Pattern A: "<event> winner/champion is/was <claimed_entity>"
    m = re.match(
        r"^(?:the\s+)?(.+?)\s+(?:winner|champion|title\s+winner|title\s+holder)\s+(?:is|was|are|were)\s+(.+)$",
        text,
        re.IGNORECASE,
    )
    if m:
        return {
            "relation": "winner_of",
            "event": m.group(1).strip(),
            "claimed_winner": m.group(2).strip(),
        }

    # Pattern B: "<claimed_entity> is/was the winner/champion of <event>"
    m = re.match(
        r"^(?:the\s+)?(.+?)\s+(?:is|was|are|were)\s+(?:the\s+)?(?:winner|champion)\s+of\s+(?:the\s+)?(.+)$",
        text,
        re.IGNORECASE,
    )
    if m:
        return {
            "relation": "winner_of",
            "event": m.group(2).strip(),
            "claimed_winner": m.group(1).strip(),
        }

    # Pattern C: "<claimed_entity> won/captured/clinched <event>"
    m = re.match(
        r"^(?:the\s+)?(.+?)\s+(?:won|captured|clinched|claimed|lifted|took\s+home)\s+(?:the\s+)?(.+)$",
        text,
        re.IGNORECASE,
    )
    if m:
        return {
            "relation": "winner_of",
            "event": re.sub(r"\s+(?:title|trophy|cup|crown|final)$", "", m.group(2).strip(), flags=re.IGNORECASE).strip(),
            "claimed_winner": m.group(1).strip(),
        }

    # Pattern E: "[in] <year> <claimed_entity> is/was [the] <event> winner/champion"
    # e.g., "2025 RCB IS THE IPL WINNER" or "in 2025 rcb is the ipl winner"
    m = re.match(
        r"^(?:in\s+)?((?:1[89]\d{2}|20\d{2}))\s+(.+?)\s+(?:is|was)\s+(?:the\s+)?(.+?)\s+(?:winner|champion|title\s+winner|title\s+holder)$",
        text,
        re.IGNORECASE,
    )
    if m:
        yr = m.group(1).strip()
        claimed = m.group(2).strip()
        ev = m.group(3).strip()
        return {
            "relation": "winner_of",
            "event": f"{yr} {ev}".strip(),
            "claimed_winner": claimed,
        }

    # Pattern D: verbless short form common in headlines/translations:
    # e.g., "2015 IPL Winner CSK" or "2015 IPL winner: CSK"
    m = re.match(
        r"^(?:the\s+)?(.+?)\s+(?:winner|champion)\s*[:\-]?\s+([A-Za-z][A-Za-z0-9&'.\-\s]{1,45})$",
        text,
        re.IGNORECASE,
    )
    if m and m.group(2).strip().lower() not in ("is", "was", "are", "were", "list", "history", "final"):
        return {
            "relation": "winner_of",
            "event": m.group(1).strip(),
            "claimed_winner": m.group(2).strip(),
        }

    return {"relation": "", "event": "", "claimed_winner": ""}


def _classify_claim_type(normalized_lower: str, years: List[str], is_time_sensitive: bool) -> str:
    """Categorize claim into a broad factual domain."""
    has_announce = any(k in normalized_lower for k in _ANNOUNCEMENT_KEYWORDS)
    has_sports = any(k in normalized_lower for k in _SPORTS_KEYWORDS)
    has_sci = any(k in normalized_lower for k in _SCIENCE_HEALTH_KEYWORDS)
    has_pol = any(k in normalized_lower for k in _POLITICAL_GOV_KEYWORDS)

    if is_time_sensitive or (has_announce and not years):
        return "announcement_live"
    if has_sports:
        return "sports_result"
    if has_sci:
        return "science_health"
    if has_pol:
        return "political_gov"
    if years:
        return "historical_fact"
    return "general_factual"


def _build_search_queries(
    normalized_text: str,
    years: List[str],
    entities: List[str],
    winner_info: Dict[str, str],
    claim_type: str,
) -> Dict[str, List[str]]:
    """Generate clean, targeted Wikipedia/Wikidata and News RSS search queries."""
    clean_no_url = _URL_PATTERN.sub("", normalized_text).strip()
    wiki_queries: List[str] = []
    news_queries: List[str] = []

    def _push(target: List[str], q: str) -> None:
        q_clean = re.sub(r"\s+", " ", q).strip(" .,;:!?")
        if len(q_clean) >= 3 and q_clean.lower() not in {x.lower() for x in target}:
            target.append(q_clean)

    # If a structured "<event> winner" claim is detected, search the event FIRST!
    # Example: "2015 Indian Premier League" hits the exact Wikipedia season page.
    if winner_info.get("event"):
        ev = winner_info["event"]
        _push(wiki_queries, ev)
        if not re.search(r"\bfinal\b", ev, re.IGNORECASE):
            _push(wiki_queries, f"{ev} final")
        _push(news_queries, f"{ev} winner")
        if winner_info.get("claimed_winner"):
            _push(news_queries, f"{ev} {winner_info['claimed_winner']}")

    # Year + main non-stopword tokens
    tokens = [
        w for w in re.findall(r"[A-Za-z0-9\-]+", clean_no_url)
        if w.lower() not in _STOPWORDS and len(w) >= 2
    ]
    compact = " ".join(tokens[:8])
    if compact:
        _push(news_queries, compact)
        if claim_type != "announcement_live":
            _push(wiki_queries, compact)

    # Entity + year query (good for historical events & biographies)
    if years and entities:
        # Prefer entities that are NOT just the year
        ent_str = " ".join([e for e in entities if not e.isdigit()][:3])
        if ent_str:
            _push(wiki_queries, f"{years[0]} {ent_str}")
            _push(news_queries, f"{years[0]} {ent_str}")

    # Direct clean sentence fallback for news search
    _push(news_queries, clean_no_url[:110])
    if not wiki_queries and entities:
        _push(wiki_queries, " ".join(entities[:4]))

    return {
        "wikipedia": wiki_queries[:4],
        "news": news_queries[:3],
    }


def extract_claim_details(text: str) -> Dict[str, object]:
    """Extract structured factual claim information from English/normalized text.

    Args:
        text: Cleaned English text (translated first if input was non-English).

    Returns:
        Structured dict with normalized text, entities, years, dates, numbers,
        locations, temporal flags, winner-claim relation, claim_type, and queries.
    """
    no_url = _URL_PATTERN.sub("", text).strip()
    normalized_text, expansions = expand_abbreviations(no_url)
    normalized_lower = normalized_text.lower()

    years = sorted(set(_YEAR_PATTERN.findall(normalized_text)))
    dates = _DATE_PATTERN.findall(normalized_text)
    numbers = _NUMBER_PATTERN.findall(normalized_text)

    temporal_matches = [
        m.group(0).lower()
        for pat in _TIME_SENSITIVE_PATTERNS
        for m in re.finditer(pat, normalized_lower)
    ]
    is_time_sensitive = len(temporal_matches) > 0

    entities = _extract_entities(no_url, normalized_text)
    locations = [
        loc for loc in _KNOWN_LOCATIONS
        if re.search(rf"\b{re.escape(loc)}\b", normalized_text, re.IGNORECASE)
    ]
    winner_info = _detect_winner_claim(normalized_text)
    claim_type = _classify_claim_type(normalized_lower, years, is_time_sensitive)

    queries = _build_search_queries(
        normalized_text=normalized_text,
        years=years,
        entities=entities,
        winner_info=winner_info,
        claim_type=claim_type,
    )

    # Extract concise content keywords for relevance filtering
    keywords = [
        w.lower()
        for w in re.findall(r"[A-Za-z0-9]{2,}", normalized_text)
        if w.lower() not in _STOPWORDS and not w.isdigit()
    ]
    # Deduplicate preserving order
    seen_kw: Set[str] = set()
    unique_keywords: List[str] = []
    for kw in keywords:
        if kw not in seen_kw:
            seen_kw.add(kw)
            unique_keywords.append(kw)

    subject = winner_info["claimed_winner"] or (entities[0] if entities else "General claim")
    relation = winner_info["relation"] or claim_type

    return {
        "original_text": text,
        "normalized_text": normalized_text,
        "expansions": expansions,
        "entities": entities,
        "locations": locations,
        "years": years,
        "dates": dates,
        "numbers": numbers,
        "temporal_terms": sorted(set(temporal_matches)),
        "is_time_sensitive": is_time_sensitive,
        "claim_type": claim_type,
        "subject": subject,
        "relation": relation,
        "winner_claim": winner_info,
        "keywords": unique_keywords[:15],
        "search_queries": queries,
    }
