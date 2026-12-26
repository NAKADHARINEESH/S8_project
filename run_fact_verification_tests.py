"""Comprehensive QA Suite for the Upgraded Fact Verification Engine.

Covers Phase 8 requirements:
- Prompt Tests 1-5 (2015 IPL CSK/MI, 2025 IPL RCB/CSK, TN colleges tomorrow)
- General historical & science claims (not IPL!)
- Misleading / conflicting sources simulation (unit test)
- Multilingual tests (English, Tamil, Hindi)
- Edge cases (empty, very short, long article)
- Network / API failure simulation (honest UNVERIFIED, no crash)
- Existing SQLite DB migration preserving legacy records
- Complete Streamlit UI click-through test
"""

import shutil
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from config import (
    DB_PATH,
    VERDICT_FALSE,
    VERDICT_MISLEADING,
    VERDICT_TRUE,
    VERDICT_UNVERIFIED,
)
from modules import fact_verifier
from modules.database import (
    delete_prediction,
    get_all_predictions,
    get_connection,
    get_statistics,
    init_db,
    parse_sources_json,
)
from modules.pipeline import analyze_news

TEMP_DB = Path("data") / "fv_qa_temp.db"
BACKUP_DB = Path("data") / "fakenews_qa_backup.db"


def run_qa() -> None:
    results = []

    def record(name: str, passed: bool, detail: str) -> None:
        results.append((name, passed, detail))
        print(f"[{'PASS' if passed else 'FAIL'}] {name} | {detail}")

    print("=" * 74)
    print("1. REQUIRED FACTUAL TEST CASES (ENGLISH, TAMIL, HINDI)")
    print("=" * 74)
    factual_cases = [
        ("Test 1: 2015 IPL winner is CSK", "2015 IPL winner is CSK", "Auto-Detect", VERDICT_FALSE, "Mumbai Indians"),
        ("Test 2: Mumbai Indians won 2015 IPL", "Mumbai Indians won the 2015 IPL title.", "Auto-Detect", VERDICT_TRUE, "Mumbai Indians"),
        ("Test 3: RCB won 2025 IPL", "RCB won the 2025 IPL title.", "Auto-Detect", VERDICT_TRUE, "Royal Challengers Bengaluru"),
        ("Test 4: CSK won 2025 IPL", "CSK won the 2025 IPL title.", "Auto-Detect", VERDICT_FALSE, "Royal Challengers Bengaluru"),
        ("Test 5: TN colleges closed tomorrow", "Tomorrow all colleges in Tamil Nadu will be closed.", "Auto-Detect", VERDICT_UNVERIFIED, ""),
        ("Test 6 (Tamil): 2015 IPL CSK", "2015 ஐபிஎல் வெற்றியாளர் சிஎஸ்கே", "Tamil", VERDICT_FALSE, "Mumbai Indians"),
        ("Test 7 (Hindi): 2015 IPL CSK", "2015 आईपीएल विजेता सीएसके है", "Hindi", VERDICT_FALSE, "Mumbai Indians"),
        ("General Historical (True): Moon landing", "Neil Armstrong was the first person to walk on the Moon in 1969.", "Auto-Detect", VERDICT_TRUE, ""),
        ("General Unknown claim", "The secret blue planet Zorgon-99 will enter Earth orbit next Tuesday.", "Auto-Detect", VERDICT_UNVERIFIED, ""),
    ]

    if TEMP_DB.exists():
        TEMP_DB.unlink()
    init_db(TEMP_DB)

    for name, text, lang, expected_verdict, must_contain_info in factual_cases:
        res = analyze_news(text, selected_language=lang, save_to_db=True, db_path=TEMP_DB)
        fv = res["fact_verification"]
        verdict_ok = fv["verdict"] == expected_verdict
        info_ok = (not must_contain_info) or (must_contain_info.lower() in fv["correct_information"].lower())
        no_fake_conf = (fv["verdict"] != VERDICT_UNVERIFIED) or (fv["verification_confidence"] is None)
        passed = res["ok"] and verdict_ok and info_ok and no_fake_conf
        detail = (
            f"verdict={fv['verdict']} (expected={expected_verdict}), "
            f"vconf={fv['verification_confidence']}, ai={res['prediction']['label']}({res['prediction']['confidence_score']}%), "
            f"disagree={res['combined']['ai_disagrees_with_evidence']}, "
            f"sources={len(fv['sources'])}, correct='{fv['correct_information']}'"
        )
        record(name, passed, detail)

    print("\n" + "=" * 74)
    print("2. INPUT VALIDATION & LONG ARTICLE")
    print("=" * 74)
    r_empty = analyze_news("   ", save_to_db=False)
    record("Empty input rejected", not r_empty["ok"], str(r_empty.get("error")))

    r_short = analyze_news("CSK won", save_to_db=False)
    record("Very short input rejected", not r_short["ok"], str(r_short.get("error")))

    long_text = (
        "According to an official statement released by the Ministry of Education, "
        "universities across the country will modernize digital literacy workshops next year. "
    ) * 35
    r_long = analyze_news(long_text, save_to_db=False, enable_fact_verification=False)
    record("Long article (500+ words) handled safely", r_long["ok"], f"ai={r_long['prediction']['label']} ({r_long['prediction']['confidence_score']}%)")

    print("\n" + "=" * 74)
    print("3. CONFLICTING SOURCES (MISLEADING) & NETWORK FAILURE SIMULATION")
    print("=" * 74)
    # Simulate conflicting reliable sources -> must return MISLEADING
    mock_conflict = {
        "items": [
            {
                "source_name": "Source A Fact-Check",
                "source_type": "Fact-Check Organization",
                "title": "Claim confirmed true",
                "snippet": "Verified report.",
                "url": "https://example.org/a",
                "published_at": "2026-12-20",
                "credibility_tier": "high",
                "origin_api": "Google Fact Check API",
                "fact_check_rating": "True",
            },
            {
                "source_name": "Source B Fact-Check",
                "source_type": "Fact-Check Organization",
                "title": "Claim refuted false",
                "snippet": "Refuted report.",
                "url": "https://example.org/b",
                "published_at": "2026-12-20",
                "credibility_tier": "high",
                "origin_api": "Google Fact Check API",
                "fact_check_rating": "False",
            },
        ],
        "status": {"Google Fact Check API": {"status": "ok", "message": "Mock conflict"}},
        "network_error": False,
    }
    with patch.object(fact_verifier, "retrieve_evidence", return_value=mock_conflict):
        c_res = fact_verifier.verify_claim("Some disputed public claim.", {"code": "en", "name": "English"})
    record(
        "Conflicting credible sources -> MISLEADING",
        c_res["verdict"] == VERDICT_MISLEADING and c_res["evidence_agreement"] == "conflicting",
        f"verdict={c_res['verdict']}, agreement={c_res['evidence_agreement']}, conf={c_res['verification_confidence']}",
    )

    # Simulate total network failure -> must return UNVERIFIED with None confidence (no fake!)
    mock_offline = {
        "items": [],
        "status": {
            "Wikipedia (EN)": {"status": "error", "message": "Network error"},
            "Google News RSS": {"status": "error", "message": "Network error"},
        },
        "network_error": True,
    }
    with patch.object(fact_verifier, "retrieve_evidence", return_value=mock_offline):
        off_res = fact_verifier.verify_claim("2015 IPL winner is CSK", {"code": "en", "name": "English"})
    record(
        "Network/API failure -> honest UNVERIFIED",
        off_res["verdict"] == VERDICT_UNVERIFIED
        and off_res["verification_confidence"] is None
        and off_res["network_error"] is True,
        f"verdict={off_res['verdict']}, vconf={off_res['verification_confidence']}, network_error={off_res['network_error']}",
    )

    print("\n" + "=" * 74)
    print("4. DATABASE MIGRATION & EXISTING RECORD PRESERVATION")
    print("=" * 74)
    if DB_PATH.exists():
        shutil.copy2(DB_PATH, BACKUP_DB)
        # Test safe migration on a copy of the REAL user DB!
        mig_copy = Path("data") / "mig_test.db"
        shutil.copy2(DB_PATH, mig_copy)
        before_count = len(get_all_predictions(db_path=DB_PATH)) if False else None
        with closing(get_connection(mig_copy)) as conn:
            before_ids = [r[0] for r in conn.execute("SELECT id FROM predictions ORDER BY id;").fetchall()]
        init_db(mig_copy)
        with closing(get_connection(mig_copy)) as conn:
            after_ids = [r[0] for r in conn.execute("SELECT id FROM predictions ORDER BY id;").fetchall()]
            cols = {r[1] for r in conn.execute("PRAGMA table_info(predictions);").fetchall()}
        mig_copy.unlink()
        record(
            "Existing DB records preserved after migration",
            before_ids == after_ids and "verification_verdict" in cols and "verification_sources_json" in cols,
            f"preserved_ids={after_ids}, new_cols_present={'verification_verdict' in cols}",
        )

    stats = get_statistics(db_path=TEMP_DB)
    saved_rows = get_all_predictions(verdict=VERDICT_FALSE, db_path=TEMP_DB)
    has_saved_links = any(len(parse_sources_json(r["verification_sources_json"])) > 0 for r in saved_rows)
    record(
        "Dashboard verdict stats & saved source links",
        stats["total_checks"] == len(factual_cases) and has_saved_links and len(saved_rows) >= 3,
        f"by_verdict={stats['by_verdict']}, false_rows={len(saved_rows)}, links_saved={has_saved_links}",
    )

    if TEMP_DB.exists():
        TEMP_DB.unlink()

    print("\n" + "=" * 74)
    print("5. STREAMLIT UI END-TO-END CHECK (UPGRADED APP.PY)")
    print("=" * 74)
    had_real = DB_PATH.exists()
    if had_real:
        shutil.copy2(DB_PATH, BACKUP_DB)
    try:
        # Migrate real DB cleanly first (preserving existing rows!)
        init_db(DB_PATH)
        before_ui_ids = {r["id"] for r in get_all_predictions()}
        at = AppTest.from_file("app.py", default_timeout=90).run()
        record("UI initial load (existing DB migrated)", len(at.exception) == 0, f"exceptions={len(at.exception)}, existing_rows={len(before_ui_ids)}")

        # Load "2015 IPL winner is CSK" demo button and click Analyze & Verify
        [b for b in at.button if "2015 IPL winner is CSK" in b.label][0].click().run()
        [b for b in at.button if b.label == "Analyze & Verify"][0].click().run()
        lr = at.session_state["last_result"]
        fv_ui = (lr or {}).get("fact_verification") or {}
        record(
            "UI Analyze & Verify -> 2015 IPL CSK = LIKELY FALSE",
            len(at.exception) == 0 and lr is not None and fv_ui.get("verdict") == VERDICT_FALSE,
            f"exceptions={len(at.exception)}, verdict={fv_ui.get('verdict')}, ai={lr['prediction']['label'] if lr else None}, disagree={lr['combined']['ai_disagrees_with_evidence'] if lr else None}",
        )

        # Remove ONLY the temporary UI test row so original DB rows stay intact
        after_ui_ids = {r["id"] for r in get_all_predictions()}
        for new_id in after_ui_ids - before_ui_ids:
            delete_prediction(new_id)
    finally:
        if had_real and BACKUP_DB.exists():
            shutil.move(BACKUP_DB, DB_PATH)

    print("\n" + "=" * 74)
    passed_count = sum(1 for _, p, _ in results if p)
    print(f"FINAL QA SUMMARY: {passed_count}/{len(results)} PASSED")
    print("=" * 74)
    if passed_count != len(results):
        raise SystemExit(1)


if __name__ == "__main__":
    run_qa()
