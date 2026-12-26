"""Multi-source real evidence retrieval module.

Queries reliable public sources ONLY — never fabricates sources, URLs, or facts:
1. Google Fact Check Tools API (optional; activated when GOOGLE_FACT_CHECK_API_KEY is set)
2. Wikipedia MediaWiki API (English + native language when non-English)
3. Wikidata API (structured facts like winner, point in time, instance of)
4. Google News RSS Search (live headlines, publishers, dates, and URLs)
"""

import os
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from functools import lru_cache
from typing import Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

import requests

from config import (
    GOOGLE_FACT_CHECK_API_KEY,
    HTTP_USER_AGENT,
    OFFICIAL_AND_FACTCHECK_DOMAINS,
    REPUTABLE_NEWS_DOMAINS,
    RETRIEVAL_TIMEOUT,
)

# Shared HTTP session with proper headers (reduces connection overhead & rate-limits)
_SESSION = requests.Session()
_SESSION.headers.update({"User-Agent": HTTP_USER_AGENT})


def _http_get(url: str, params: dict, timeout: int = RETRIEVAL_TIMEOUT) -> requests.Response:
    """GET helper with a single polite retry on HTTP 429 rate-limit."""
    resp = _SESSION.get(url, params=params, timeout=timeout)
    if resp.status_code == 429:
        time.sleep(1.2)
        resp = _SESSION.get(url, params=params, timeout=timeout)
    return resp

# Native Wikipedia language codes supported cleanly
_WIKI_LANG_CODES = {
    "en", "hi", "ta", "ml", "te", "kn", "bn", "mr", "gu", "pa", "ur",
    "es", "fr", "de", "pt", "it", "ru", "ar", "ja", "ko", "tr", "id", "vi",
}


def _get_fact_check_api_key() -> str:
    """Read optional API key safely from env var or Streamlit secrets."""
    key = os.environ.get("GOOGLE_FACT_CHECK_API_KEY", "").strip() or GOOGLE_FACT_CHECK_API_KEY
    if key:
        return key
    try:
        import streamlit as st
        if "GOOGLE_FACT_CHECK_API_KEY" in st.secrets:
            return str(st.secrets["GOOGLE_FACT_CHECK_API_KEY"]).strip()
    except Exception:
        pass
    return ""


def _classify_domain(url: str, source_name: str = "") -> Dict[str, str]:
    """Assign source_type and credibility_tier based on real domain."""
    host = ""
    if url:
        try:
            host = (urlparse(url).hostname or "").lower().lstrip("www.")
        except Exception:
            host = ""

    for dom in OFFICIAL_AND_FACTCHECK_DOMAINS:
        if host == dom or host.endswith(f".{dom}"):
            is_fc = any(k in dom for k in ("fact", "altnews", "boomlive", "snopes", "politifact", "vishvas", "newschecker"))
            return {
                "source_type": "Fact-Check Organization" if is_fc else "Official Website",
                "credibility_tier": "high",
            }

    if "wikipedia.org" in host or "wikidata.org" in host:
        return {"source_type": "Encyclopedia / Knowledge Base", "credibility_tier": "high"}

    for dom in REPUTABLE_NEWS_DOMAINS:
        if host == dom or host.endswith(f".{dom}"):
            return {"source_type": "Reputable News", "credibility_tier": "high"}

    # Fallback check on publisher name for Google News RSS links
    sname = (source_name or "").lower()
    reputable_names = (
        "reuters", "associated press", "bbc", "the hindu", "indian express",
        "economic times", "ndtv", "hindustan times", "times of india",
        "espncricinfo", "cricbuzz", "livemint", "business standard",
        "news minute", "india today", "deccan herald", "al jazeera",
        "guardian", "new york times", "cnn", "cnbc", "pib", "government",
        "press information bureau", "alt news", "boom", "dinamalar",
        "daily thanthi", "amar ujala", "dainik jagran", "dainik bhaskar",
        "onmanorama", "sportstar",
    )
    if any(n in sname for n in reputable_names):
        return {"source_type": "Reputable News", "credibility_tier": "high"}

    # Downgrade social media / UGC platforms so they never act as authoritative proof
    social_names = ("facebook", "instagram", "twitter", "reddit", "youtube", "tiktok", "telegram", "whatsapp", "quora")
    if any(soc in host or soc in sname for soc in social_names):
        return {"source_type": "Social Media Post", "credibility_tier": "low"}

    return {"source_type": "News Source", "credibility_tier": "medium"}


def _fetch_google_fact_check(query: str) -> Dict[str, object]:
    """Query Google Fact Check Tools API if an API key is configured."""
    api_key = _get_fact_check_api_key()
    if not api_key:
        return {
            "status": "not_configured",
            "message": "Optional API key (GOOGLE_FACT_CHECK_API_KEY) not set.",
            "items": [],
        }

    try:
        resp = _http_get(
            "https://factchecktools.googleapis.com/v1alpha1/claims:search",
            params={"query": query, "key": api_key, "pageSize": 5},
        )
        if resp.status_code != 200:
            return {
                "status": "error",
                "message": f"HTTP {resp.status_code}",
                "items": [],
            }
        data = resp.json()
        claims = data.get("claims", [])
        items: List[Dict[str, object]] = []
        for c in claims:
            for review in c.get("claimReview", [])[:1]:
                publisher = (review.get("publisher") or {}).get("name", "Fact-Checker")
                url = review.get("url", "")
                rating = review.get("textualRating", "")
                title = review.get("title") or c.get("text", "")
                pub_date = review.get("reviewDate", "")
                snippet = f"Claim: {c.get('text', '')} | Fact-check rating: {rating} (by {publisher})."
                items.append({
                    "source_name": publisher,
                    "source_type": "Fact-Check Organization",
                    "title": title,
                    "snippet": snippet,
                    "url": url,
                    "published_at": pub_date[:10] if pub_date else "",
                    "credibility_tier": "high",
                    "origin_api": "Google Fact Check API",
                    "fact_check_rating": rating,
                })
        return {
            "status": "ok" if items else "no_results",
            "message": f"Found {len(items)} fact-check record(s)." if items else "No matching fact-checks.",
            "items": items,
        }
    except requests.RequestException as exc:
        return {"status": "error", "message": f"Network error: {exc}", "items": []}


def _score_wiki_title(title: str, years: List[str], keywords: List[str]) -> float:
    """Rank Wikipedia titles — strongly penalize wrong-year season pages!"""
    t_low = title.lower()
    score = 0.0

    title_years = set(re.findall(r"\b(1[89]\d{2}|20\d{2})\b", t_low))
    if years:
        target_years = set(years)
        if title_years & target_years:
            score += 6.0  # Strong bonus for exact year match!
        elif title_years and not (title_years & target_years):
            score -= 8.0  # Strong penalty for WRONG year (e.g. 2025 vs 2015)!

    for kw in keywords[:8]:
        if len(kw) >= 3 and kw in t_low:
            score += 1.5

    if "final" in t_low:
        score += 1.2
    if "list of" in t_low:
        score -= 0.5
    return score


_WIKI_SEARCH_CACHE: Dict[Tuple[str, str], Tuple[str, ...]] = {}
_WIKI_EXTRACT_CACHE: Dict[Tuple[str, str], Tuple[str, str, str]] = {}
_WIKIDATA_CACHE: Dict[Tuple[str, Tuple[str, ...]], Dict[str, object]] = {}


def _cached_wiki_search(lang_code: str, query: str) -> Tuple[int, Tuple[str, ...], str]:
    """Wikipedia search with success-only caching (never caches transient errors)."""
    key = (lang_code, query.lower())
    if key in _WIKI_SEARCH_CACHE:
        return 200, _WIKI_SEARCH_CACHE[key], ""
    base_url = f"https://{lang_code}.wikipedia.org/w/api.php"
    try:
        resp = _http_get(
            base_url,
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": 5,
                "format": "json",
            },
        )
        if resp.status_code != 200:
            return resp.status_code, (), f"HTTP {resp.status_code}"
        titles = tuple(
            hit.get("title", "")
            for hit in resp.json().get("query", {}).get("search", [])
            if hit.get("title")
        )
        _WIKI_SEARCH_CACHE[key] = titles
        return 200, titles, ""
    except requests.RequestException as exc:
        return 0, (), f"Network error: {exc}"


def _cached_wiki_extract(lang_code: str, title: str) -> Optional[Tuple[str, str, str]]:
    """Wikipedia extract with success-only caching."""
    key = (lang_code, title.lower())
    if key in _WIKI_EXTRACT_CACHE:
        return _WIKI_EXTRACT_CACHE[key]
    base_url = f"https://{lang_code}.wikipedia.org/w/api.php"
    try:
        resp = _http_get(
            base_url,
            params={
                "action": "query",
                "titles": title,
                "prop": "extracts|info",
                "exintro": True,
                "explaintext": True,
                "inprop": "url",
                "redirects": 1,
                "format": "json",
            },
        )
        if resp.status_code != 200:
            return None
        pages = resp.json().get("query", {}).get("pages", {})
        for pid, page in pages.items():
            if pid == "-1":
                continue
            extract = (page.get("extract") or "").strip()
            if extract:
                val = (
                    str(page.get("title", title)),
                    extract[:2200],
                    str(page.get("fullurl", "")),
                )
                _WIKI_EXTRACT_CACHE[key] = val
                return val
    except requests.RequestException:
        return None
    return None


def _fetch_wikipedia(
    queries: List[str],
    years: List[str],
    keywords: List[str],
    lang_code: str = "en",
) -> Dict[str, object]:
    """Search Wikipedia and retrieve the highest-relevance article extracts."""
    candidate_titles: List[str] = []
    seen_titles: Set[str] = set()
    had_network_error = False
    last_error = ""

    for q in queries[:3]:
        status_code, titles, err = _cached_wiki_search(lang_code, q)
        if status_code != 200:
            had_network_error = True
            last_error = err
            continue
        for title in titles:
            if title.lower() not in seen_titles:
                seen_titles.add(title.lower())
                candidate_titles.append(title)
        # Early exit: stop issuing extra searches if we already found a strong exact match!
        if candidate_titles and max(
            _score_wiki_title(t, years, keywords) for t in candidate_titles
        ) >= 6.0:
            break

    if not candidate_titles:
        if had_network_error:
            return {"status": "error", "message": last_error, "items": []}
        return {"status": "no_results", "message": "No matching Wikipedia articles found.", "items": []}

    ranked = sorted(
        candidate_titles,
        key=lambda t: _score_wiki_title(t, years, keywords),
        reverse=True,
    )

    items: List[Dict[str, object]] = []
    for title in ranked[:2]:
        if years and _score_wiki_title(title, years, keywords) < -2.0:
            continue
        cached = _cached_wiki_extract(lang_code, title)
        if cached:
            res_title, extract, fullurl = cached
            items.append({
                "source_name": f"Wikipedia ({lang_code.upper()})",
                "source_type": "Encyclopedia / Knowledge Base",
                "title": res_title,
                "snippet": extract,
                "url": fullurl,
                "published_at": "",
                "credibility_tier": "high",
                "origin_api": f"Wikipedia API ({lang_code})",
            })

    if not items:
        return {
            "status": "error" if had_network_error else "no_results",
            "message": last_error if had_network_error else "No relevant Wikipedia extracts.",
            "items": [],
        }

    return {
        "status": "ok",
        "message": f"Retrieved {len(items)} Wikipedia article(s) ({lang_code.upper()}).",
        "items": items,
    }


@lru_cache(maxsize=128)
def _fetch_wikidata_entity_label(entity_id: str) -> str:
    """Resolve a Wikidata Q-ID into its English label (cached)."""
    try:
        r = _http_get(
            "https://www.wikidata.org/w/api.php",
            params={
                "action": "wbgetentities",
                "ids": entity_id,
                "props": "labels",
                "languages": "en",
                "format": "json",
            },
        )
        if r.status_code == 200:
            return (
                r.json()
                .get("entities", {})
                .get(entity_id, {})
                .get("labels", {})
                .get("en", {})
                .get("value", entity_id)
            )
    except requests.RequestException:
        pass
    return entity_id


def _cached_wikidata_lookup(query: str, years_key: Tuple[str, ...]) -> Dict[str, object]:
    """Wikidata structured fact lookup with success-only caching."""
    cache_key = (query.lower(), years_key)
    if cache_key in _WIKIDATA_CACHE:
        return _WIKIDATA_CACHE[cache_key]
    try:
        resp = _http_get(
            "https://www.wikidata.org/w/api.php",
            params={
                "action": "wbsearchentities",
                "search": query,
                "language": "en",
                "limit": 3,
                "format": "json",
            },
        )
        if resp.status_code != 200:
            return {"status": "error", "message": f"HTTP {resp.status_code}", "items": []}

        hits = resp.json().get("search", [])
        if not hits:
            return {"status": "no_results", "message": "No matching Wikidata entity.", "items": []}

        years_set = set(years_key)
        chosen = None
        for h in hits:
            label = h.get("label", "")
            hit_years = set(re.findall(r"\b(1[89]\d{2}|20\d{2})\b", label))
            if years_set and hit_years and not (hit_years & years_set):
                continue
            chosen = h
            break
        if not chosen:
            return {"status": "no_results", "message": "No year-matching Wikidata entity.", "items": []}

        qid = chosen["id"]
        ent_resp = _http_get(
            "https://www.wikidata.org/w/api.php",
            params={
                "action": "wbgetentities",
                "ids": qid,
                "props": "claims|descriptions|labels",
                "languages": "en",
                "format": "json",
            },
        )
        if ent_resp.status_code != 200:
            return {"status": "error", "message": f"HTTP {ent_resp.status_code}", "items": []}

        entity = ent_resp.json().get("entities", {}).get(qid, {})
        claims = entity.get("claims", {})
        label = (entity.get("labels") or {}).get("en", {}).get("value", chosen.get("label", qid))
        desc = (entity.get("descriptions") or {}).get("en", {}).get("value", "")

        facts: List[str] = []
        for prop_id, prop_name in [("P1346", "Winner"), ("P35", "Head of state"), ("P6", "Head of government")]:
            for stmt in claims.get(prop_id, [])[:3]:
                dv = ((stmt.get("mainsnak") or {}).get("datavalue") or {}).get("value", {})
                if isinstance(dv, dict) and "id" in dv:
                    resolved = _fetch_wikidata_entity_label(dv["id"])
                    if prop_id == "P1346":
                        facts.append(f"The winner of {label} was {resolved}.")
                    else:
                        facts.append(f"{prop_name} of {label}: {resolved}.")

        if not facts:
            return {"status": "no_results", "message": f"Wikidata item {qid} had no structured claim fields.", "items": []}

        result = {
            "status": "ok",
            "message": f"Retrieved structured facts from Wikidata ({qid}).",
            "items": [{
                "source_name": "Wikidata",
                "source_type": "Encyclopedia / Knowledge Base",
                "title": f"{label} ({qid})" + (f" — {desc}" if desc else ""),
                "snippet": " ".join(facts),
                "url": f"https://www.wikidata.org/wiki/{qid}",
                "published_at": "",
                "credibility_tier": "high",
                "origin_api": "Wikidata API",
            }],
        }
        _WIKIDATA_CACHE[cache_key] = result
        return result
    except requests.RequestException as exc:
        return {"status": "error", "message": f"Network error: {exc}", "items": []}


def _fetch_wikidata(queries: List[str], years: List[str]) -> Dict[str, object]:
    """Query Wikidata structured facts (e.g. winner P1346)."""
    if not queries:
        return {"status": "no_results", "message": "No query for Wikidata.", "items": []}
    return _cached_wikidata_lookup(queries[0], tuple(sorted(years)))


def _parse_pub_date(pub_raw: str) -> Dict[str, object]:
    """Parse RSS RFC-822 date into YYYY-MM-DD and age in days."""
    if not pub_raw:
        return {"date_str": "", "age_days": None}
    try:
        dt = parsedate_to_datetime(pub_raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        now = datetime.now(timezone.utc)
        age_days = max(0, int((now - dt).total_seconds() // 86400))
        return {"date_str": dt.strftime("%Y-%m-%d"), "age_days": age_days}
    except Exception:
        return {"date_str": pub_raw[:16], "age_days": None}


def _fetch_google_news_rss(queries: List[str], max_items: int = 6) -> Dict[str, object]:
    """Fetch live news headlines and links from Google News RSS search."""
    if not queries:
        return {"status": "no_results", "message": "No query for news search.", "items": []}

    headers = {"User-Agent": HTTP_USER_AGENT}
    items: List[Dict[str, object]] = []
    seen_titles: Set[str] = set()
    had_error = False
    last_error = ""

    for q in queries[:2]:
        try:
            resp = _http_get(
                "https://news.google.com/rss/search",
                params={"q": q, "hl": "en-IN", "gl": "IN", "ceid": "IN:en"},
            )
            if resp.status_code != 200:
                had_error = True
                last_error = f"HTTP {resp.status_code}"
                continue

            root = ET.fromstring(resp.text)
            for node in root.findall(".//item")[:max_items]:
                title = (node.findtext("title") or "").strip()
                link = (node.findtext("link") or "").strip()
                pub_raw = (node.findtext("pubDate") or "").strip()
                source_el = node.find("source")
                source_name = (source_el.text or "News Publisher").strip() if source_el is not None else "News Publisher"
                source_url = source_el.attrib.get("url", "") if source_el is not None else ""

                # Strip trailing " - Publisher" Google News suffix from title
                clean_title = re.sub(r"\s+-\s+[^-]+$", "", title).strip() or title
                norm_key = clean_title.lower()
                if not clean_title or norm_key in seen_titles:
                    continue
                seen_titles.add(norm_key)

                dom_info = _classify_domain(source_url or link, source_name)
                date_info = _parse_pub_date(pub_raw)
                items.append({
                    "source_name": source_name,
                    "source_type": dom_info["source_type"],
                    "title": clean_title,
                    "snippet": clean_title,
                    "url": link,
                    "published_at": date_info["date_str"],
                    "age_days": date_info["age_days"],
                    "credibility_tier": dom_info["credibility_tier"],
                    "origin_api": "Google News RSS",
                })
        except (requests.RequestException, ET.ParseError) as exc:
            had_error = True
            last_error = f"News retrieval error: {exc}"

    if not items:
        return {
            "status": "error" if had_error else "no_results",
            "message": last_error if had_error else "No matching recent news articles.",
            "items": [],
        }

    return {
        "status": "ok",
        "message": f"Retrieved {len(items)} news headline(s).",
        "items": items[:max_items],
    }


def retrieve_evidence(
    claim_details: Dict[str, object],
    original_text: str,
    original_lang_code: str = "en",
) -> Dict[str, object]:
    """Query all configured reliable sources and combine evidence items."""
    queries = claim_details["search_queries"]
    wiki_queries = list(queries.get("wikipedia", []))
    news_queries = list(queries.get("news", []))
    years = list(claim_details.get("years", []))
    keywords = list(claim_details.get("keywords", []))
    is_time_sensitive = bool(claim_details.get("is_time_sensitive"))

    all_items: List[Dict[str, object]] = []
    status: Dict[str, Dict[str, object]] = {}

    # 1. Google Fact Check Tools API (optional, key-based)
    fc_query = news_queries[0] if news_queries else claim_details["normalized_text"]
    fc_res = _fetch_google_fact_check(fc_query)
    status["Google Fact Check API"] = {"status": fc_res["status"], "message": fc_res["message"]}
    all_items.extend(fc_res["items"])

    # 2. Wikipedia EN (skip for purely "tomorrow/today" live announcements unless relevant)
    if not is_time_sensitive and wiki_queries:
        wiki_res = _fetch_wikipedia(wiki_queries, years, keywords, lang_code="en")
        status["Wikipedia (EN)"] = {"status": wiki_res["status"], "message": wiki_res["message"]}
        all_items.extend(wiki_res["items"])

        # Also query Wikidata structured claims for historical/sports/political claims
        wd_res = _fetch_wikidata(wiki_queries, years)
        status["Wikidata"] = {"status": wd_res["status"], "message": wd_res["message"]}
        all_items.extend(wd_res["items"])
    else:
        status["Wikipedia (EN)"] = {
            "status": "skipped",
            "message": "Skipped for time-sensitive announcement (live news checked instead).",
        }
        status["Wikidata"] = {
            "status": "skipped",
            "message": "Skipped for time-sensitive announcement.",
        }

    # 3. Native-language Wikipedia if input was non-English and not time-sensitive
    norm_lang = (original_lang_code or "en").lower()
    if not is_time_sensitive and norm_lang != "en" and norm_lang in _WIKI_LANG_CODES:
        native_res = _fetch_wikipedia([original_text[:100]], years, keywords, lang_code=norm_lang)
        status[f"Wikipedia ({norm_lang.upper()})"] = {
            "status": native_res["status"],
            "message": native_res["message"],
        }
        # Keep URLs/metadata; we keep English items prioritized for NLI alignment
        all_items.extend(native_res["items"][:1])

    # 4. Google News RSS (great for recent events AND live/tomorrow announcements!)
    news_res = _fetch_google_news_rss(news_queries, max_items=6)
    status["Google News RSS"] = {"status": news_res["status"], "message": news_res["message"]}
    all_items.extend(news_res["items"])

    # Detect complete network failure honestly
    active_statuses = [
        v["status"] for v in status.values()
        if v["status"] not in ("skipped", "not_configured")
    ]
    all_failed = bool(active_statuses) and all(s == "error" for s in active_statuses)

    return {
        "items": all_items,
        "status": status,
        "network_error": all_failed,
    }
