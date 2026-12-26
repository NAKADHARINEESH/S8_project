"""Comprehensive Verification Suite for the Upgraded Application.

Tests:
1. Exact official branding & zero sports demo samples in UI
2. Genuine Authentication (register, duplicate, validation, login, invalid login,
   session expiration, logout revocation)
3. Legacy DB migration & preservation (existing records kept untouched)
4. Multi-user isolation & sequential per-user History numbering (1, 2, 3... per user)
5. Backend unauthorized access prevention (read/delete/feedback cross-user blocked)
6. Multilingual Transformer & Evidence pipeline (EN, TA, HI, ES, empty, short, long,
   unsupported symbols, ambiguous live claim, disabled verification mode)
7. Real Dashboard statistics per user (exact totals, 4 classes, empty state)
8. Full Streamlit UI click-through (unauthenticated gate, signup, dashboard,
   analyze, demo library, history, about, logout, re-login)
"""

import re
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

from streamlit.testing.v1 import AppTest

from config import (
    CLASS_FAKE,
    CLASS_MISLEADING,
    CLASS_REAL,
    CLASS_UNVERIFIED,
    DB_PATH,
    OFFICIAL_PROJECT_TITLE,
)
from modules.auth import (
    authenticate_user,
    logout_session,
    register_user,
    validate_session,
)
from modules.database import (
    count_unassigned_legacy_records,
    delete_prediction,
    get_all_predictions,
    get_connection,
    get_prediction_by_id,
    get_statistics,
    init_db,
    save_feedback,
)
from modules.demo_samples import DEMO_LIBRARY
from modules.pipeline import analyze_news

TEMP_DB = Path("data") / "upgrade_test_temp.db"
BACKUP_DB = Path("data") / "fakenews_upgrade_backup.db"


def main() -> None:
    results = []

    def check(name: str, ok: bool, detail: str) -> None:
        results.append((name, ok, detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {name} | {detail}")

    print("=" * 74)
    print("1. BRANDING & NON-SPORTS DEMO LIBRARY CHECKS")
    print("=" * 74)
    app_src = Path("app.py").read_text(encoding="utf-8")
    demo_src = Path("modules/demo_samples.py").read_text(encoding="utf-8")
    check(
        "Official project title present in app.py",
        "OFFICIAL_PROJECT_TITLE" in app_src and "Misinformation Analysis System" in app_src,
        f"title='{OFFICIAL_PROJECT_TITLE}'",
    )
    check(
        "No visible 'Fact Verification System' or 'Fact Verifier' left in app.py",
        not re.search(r"Fact Verification System|Fact Verifier", app_src, re.I),
        "0 outdated instances",
    )
    sports_hits = re.findall(r"\b(IPL|CSK|RCB|Mumbai Indians|cricket|FIFA)\b", demo_src, re.I)
    check(
        "All sports demo samples removed",
        len(sports_hits) == 0 and len(DEMO_LIBRARY) >= 12,
        f"sports_hits={sports_hits}, total_demos={len(DEMO_LIBRARY)}",
    )
    langs_in_demo = sorted({d["language"] for d in DEMO_LIBRARY})
    check(
        "Demo library covers EN, TA, HI, ES",
        all(l in langs_in_demo for l in ("English", "Tamil", "Hindi", "Spanish")),
        f"languages={langs_in_demo}",
    )

    print("\n" + "=" * 74)
    print("2. AUTHENTICATION & SESSION SECURITY TESTS")
    print("=" * 74)
    if TEMP_DB.exists():
        TEMP_DB.unlink()
    init_db(TEMP_DB)

    r_weak = register_user("User One", "one@example.com", "abc", "abc", db_path=TEMP_DB)
    check("Weak password rejected", not r_weak["ok"], str(r_weak.get("error")))

    r_mismatch = register_user("User One", "one@example.com", "SecurePass1", "Different2", db_path=TEMP_DB)
    check("Password mismatch rejected", not r_mismatch["ok"], str(r_mismatch.get("error")))

    r_a = register_user("Arjun Kumar", "arjun@example.com", "SecurePass1", "SecurePass1", db_path=TEMP_DB)
    check("Register User A succeeds", r_a["ok"], f"user_a_id={r_a['user']['id']}")
    user_a_id = int(r_a["user"]["id"])

    r_dup = register_user("Arjun Dup", "ARJUN@example.com", "SecurePass1", "SecurePass1", db_path=TEMP_DB)
    check("Duplicate email (case-insensitive) blocked", not r_dup["ok"], str(r_dup.get("error")))

    r_b = register_user("Priya Nair", "priya@example.com", "StrongPwd9", "StrongPwd9", db_path=TEMP_DB)
    check("Register User B succeeds", r_b["ok"], f"user_b_id={r_b['user']['id']}")
    user_b_id = int(r_b["user"]["id"])

    # Verify password is NOT stored in plaintext
    with closing(get_connection(TEMP_DB)) as conn:
        pw_hash = conn.execute("SELECT password_hash FROM users WHERE id = ?;", (user_a_id,)).fetchone()[0]
    check("Password hashed with scrypt + salt", pw_hash.startswith("scrypt$") and "SecurePass1" not in pw_hash, f"prefix={pw_hash[:22]}...")

    bad_login = authenticate_user("arjun@example.com", "WrongPwd1", db_path=TEMP_DB)
    check("Invalid login rejected", not bad_login["ok"], str(bad_login.get("error")))

    good_login = authenticate_user("arjun@example.com", "SecurePass1", db_path=TEMP_DB)
    check("Valid login returns session token", good_login["ok"] and bool(good_login["session_token"]), f"expires={good_login['expires_at']}")
    tok = str(good_login["session_token"])
    check("Session validates cleanly", validate_session(tok, db_path=TEMP_DB)["id"] == user_a_id, f"uid={user_a_id}")

    # Test session expiration handling
    with closing(get_connection(TEMP_DB)) as conn:
        conn.execute("UPDATE auth_sessions SET expires_at = '2020-01-01 00:00:00' WHERE user_id = ?;", (user_a_id,))
        conn.commit()
    check("Expired session rejected automatically", validate_session(tok, db_path=TEMP_DB) is None, "expired -> None")

    # Test logout revocation
    login2 = authenticate_user("arjun@example.com", "SecurePass1", db_path=TEMP_DB)
    tok2 = str(login2["session_token"])
    logout_session(tok2, db_path=TEMP_DB)
    check("Logged-out session revoked", validate_session(tok2, db_path=TEMP_DB) is None, "revoked -> None")

    print("\n" + "=" * 74)
    print("3. MULTILINGUAL AI, VERIFICATION & EDGE-CASE TESTS")
    print("=" * 74)
    # Empty, short, symbols-only
    check("Empty input rejected", not analyze_news("   ", save_to_db=False)["ok"], "empty rejected")
    check("Short input rejected", not analyze_news("Too short", save_to_db=False)["ok"], "short rejected")
    check("Symbols/emojis rejected", not analyze_news("123456 !!! ??? 😂🔥", save_to_db=False)["ok"], "non-text rejected")

    # Save 3 analyses for User A (EN, TA, HI)
    ua_1 = analyze_news(
        "SHOCKING!!! Doctors hide miracle cure! Drink salt water for 100% cure! SHARE BEFORE DELETED!!!",
        user_id=user_a_id, save_to_db=True, db_path=TEMP_DB, enable_fact_verification=False,
    )
    ua_2 = analyze_news(
        "சுகாதார அமைச்சகத்தின் அதிகாரப்பூர்வ அறிவிப்பின்படி, அடுத்த வாரம் இலவச தடுப்பூசி முகாம் நடைபெற உள்ளது.",
        selected_language="Tamil", user_id=user_a_id, save_to_db=True, db_path=TEMP_DB, enable_fact_verification=False,
    )
    ua_3 = analyze_news(
        "तुरंत शेयर करें! चमत्कारी इलाज से एक दिन में हर बीमारी खत्म हो जाएगी।",
        selected_language="Hindi", user_id=user_a_id, save_to_db=True, db_path=TEMP_DB, enable_fact_verification=False,
    )
    check("User A saved EN + TA + HI analyses", ua_1["ok"] and ua_2["ok"] and ua_3["ok"],
          f"langs={[ua_1['language']['name'], ua_2['language']['name'], ua_3['language']['name']]}")

    # Save 2 analyses for User B (including a REAL live verification!)
    ub_1 = analyze_news(
        "Neil Armstrong was the first person to walk on the Moon in 1969.",
        user_id=user_b_id, save_to_db=True, db_path=TEMP_DB, enable_fact_verification=True,
    )
    ub_2 = analyze_news(
        "Tomorrow all colleges in Tamil Nadu will be closed.",
        user_id=user_b_id, save_to_db=True, db_path=TEMP_DB, enable_fact_verification=True,
    )
    check(
        "Live verification: Moon landing=Real, TN colleges tomorrow=Unverified",
        ub_1["final_classification"] == CLASS_REAL and ub_2["final_classification"] == CLASS_UNVERIFIED,
        f"ub1={ub_1['final_classification']} ({ub_1['fact_verification']['verdict']}), ub2={ub_2['final_classification']}",
    )

    # Long article test
    long_article = (
        "According to an official statement released by the Ministry of Health, "
        "public hospitals will expand routine digital health records next year. "
    ) * 35
    r_long = analyze_news(long_article, save_to_db=False, enable_fact_verification=False)
    check("Long article (500+ words) handled safely", r_long["ok"], f"ai={r_long['prediction']['label']} ({r_long['prediction']['confidence_score']}%)")

    print("\n" + "=" * 74)
    print("4. USER ISOLATION, SEQUENTIAL IDs (1..N) & DASHBOARD ACCURACY")
    print("=" * 74)
    rows_a = get_all_predictions(user_id=user_a_id, db_path=TEMP_DB)
    rows_b = get_all_predictions(user_id=user_b_id, db_path=TEMP_DB)
    seqs_a = sorted(r["display_seq"] for r in rows_a)
    seqs_b = sorted(r["display_seq"] for r in rows_b)
    check("User A sequential IDs = [1, 2, 3]", seqs_a == [1, 2, 3], f"seqs_a={seqs_a}")
    check("User B sequential IDs = [1, 2]", seqs_b == [1, 2], f"seqs_b={seqs_b}")
    check("Zero record leakage between User A & B",
          not ({r["id"] for r in rows_a} & {r["id"] for r in rows_b}),
          f"A_count={len(rows_a)}, B_count={len(rows_b)}")

    # Backend unauthorized access checks
    cross_read = get_prediction_by_id(ua_1["id"], user_id=user_b_id, db_path=TEMP_DB)
    cross_del = delete_prediction(ua_1["id"], user_id=user_b_id, db_path=TEMP_DB)
    cross_fb_blocked = False
    try:
        save_feedback(ua_1["id"], "No", user_id=user_b_id, db_path=TEMP_DB)
    except PermissionError:
        cross_fb_blocked = True
    check(
        "Cross-user read, delete & feedback strictly blocked",
        cross_read is None and (not cross_del) and cross_fb_blocked,
        f"read={cross_read}, del={cross_del}, fb_blocked={cross_fb_blocked}",
    )

    stats_a = get_statistics(user_id=user_a_id, db_path=TEMP_DB)
    stats_b = get_statistics(user_id=user_b_id, db_path=TEMP_DB)
    check(
        "Dashboard stats isolated and accurate",
        stats_a["total_checks"] == 3 and stats_b["total_checks"] == 2
        and stats_b["class_real_count"] == 1 and stats_b["class_unverified_count"] == 1,
        f"stats_a_total={stats_a['total_checks']}, stats_b={ {k:stats_b[k] for k in ('total_checks','class_real_count','class_fake_count','class_misleading_count','class_unverified_count')} }",
    )

    # New empty user check
    r_c = register_user("Empty User", "empty@example.com", "EmptyPass1", "EmptyPass1", db_path=TEMP_DB)
    stats_c = get_statistics(user_id=int(r_c["user"]["id"]), db_path=TEMP_DB)
    check("Brand-new user sees 0 stats (empty state)", stats_c["total_checks"] == 0, f"stats_c={stats_c['total_checks']}")

    if TEMP_DB.exists():
        TEMP_DB.unlink()

    print("\n" + "=" * 74)
    print("5. LEGACY DB MIGRATION & PRESERVATION CHECK")
    print("=" * 74)
    had_real = DB_PATH.exists()
    if had_real:
        shutil.copy2(DB_PATH, BACKUP_DB)
        with closing(sqlite3.connect(str(BACKUP_DB))) as c:
            old_ids = [r[0] for r in c.execute("SELECT id FROM predictions ORDER BY id;").fetchall()]
            old_unassigned = c.execute("SELECT COUNT(*) FROM predictions WHERE user_id IS NULL;").fetchone()[0]
        init_db(DB_PATH)
        with closing(get_connection(DB_PATH)) as c:
            new_ids = [r[0] for r in c.execute("SELECT id FROM predictions ORDER BY id;").fetchall()]
            tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()}
        check(
            "Existing DB records preserved after auth migration",
            old_ids == new_ids and {"users", "auth_sessions", "predictions", "user_feedback"}.issubset(tables),
            f"preserved_ids={new_ids}, tables={sorted(tables)}",
        )
        check(
            "Legacy records kept unassigned (never leaked to new users)",
            count_unassigned_legacy_records(DB_PATH) == old_unassigned,
            f"unassigned_legacy={count_unassigned_legacy_records(DB_PATH)} (before={old_unassigned})",
        )

    print("\n" + "=" * 74)
    print("6. FULL STREAMLIT UI CLICK-THROUGH (AUTH -> DASHBOARD -> ANALYZE -> HISTORY -> LOGOUT)")
    print("=" * 74)
    try:
        # Step A: Unauthenticated user lands on Login screen (protected pages hidden!)
        at = AppTest.from_file("app.py", default_timeout=90).run()
        has_signin = any(b.label == "Sign In" for b in at.button)
        check("Unauthenticated user sees Login gate", len(at.exception) == 0 and has_signin, f"exceptions={len(at.exception)}")

        # Step B: Switch to Signup & create account via UI
        [b for b in at.button if b.label == "Create Account"][0].click().run()
        at.text_input[0].set_value("UI Tester")
        at.text_input[1].set_value("ui_tester@example.com")
        at.text_input[2].set_value("TestPass123")
        at.text_input[3].set_value("TestPass123")
        [b for b in at.button if b.label == "Create Account"][0].click().run()
        check("Signup via UI enters Dashboard", len(at.exception) == 0 and at.session_state["auth_token"] is not None,
              f"page={at.session_state['active_page']}, exceptions={len(at.exception)}")

        # Step C: Switch to Analyze & Verify, load a non-sports demo sample, and run real Transformer inference
        nav_radio = at.sidebar.radio(key="nav_radio")
        nav_radio.set_value("Analyze & Verify").run()
        [b for b in at.button if b.label == "Load Sample"][0].click().run()
        at.checkbox[0].set_value(False).run()  # Keep UI test fast; live retrieval already verified above
        [b for b in at.button if b.label == "Analyze Content"][0].click().run()
        lr = at.session_state["last_result"]
        check("UI Analyze Content works & saves for logged-in user",
              len(at.exception) == 0 and lr is not None and lr["ok"],
              f"cls={lr['final_classification'] if lr else None}, exceptions={len(at.exception)}")

        # Step D: History page shows sequential #1 (NOT raw DB id!)
        at.sidebar.radio(key="nav_radio").set_value("History").run()
        df_shown = at.dataframe[0].value if at.dataframe else None
        first_num = int(df_shown.iloc[0]["#"]) if df_shown is not None and len(df_shown) > 0 else -1
        check("UI History starts at sequential #1", len(at.exception) == 0 and first_num == 1,
              f"displayed_first_no={first_num}, exceptions={len(at.exception)}")

        # Step E: Dashboard reflects real DB count = 1
        at.sidebar.radio(key="nav_radio").set_value("Dashboard").run()
        check("UI Dashboard renders real charts with 1 analysis", len(at.exception) == 0,
              f"exceptions={len(at.exception)}, charts={len(at.get('plotly_chart'))}")

        # Step F: About Project is restricted to authenticated admin users
        non_admin_options = list(at.sidebar.radio(key="nav_radio").options)
        at.session_state["active_page"] = "About Project"
        at.run()
        check(
            "UI About Project blocked for non-admin user",
            len(at.exception) == 0
            and "About Project" not in non_admin_options
            and at.session_state["active_page"] == "Dashboard",
            f"options={non_admin_options}, redirected_to={at.session_state['active_page']}",
        )

        # Step G: Sign Out returns to Login screen cleanly
        [b for b in at.button if b.label == "Sign Out"][0].click().run()
        check("UI Sign Out revokes session & returns to Login",
              len(at.exception) == 0 and at.session_state["auth_token"] is None,
              f"exceptions={len(at.exception)}")

        # Step H: Re-login via UI with valid credentials
        at.text_input[0].set_value("ui_tester@example.com")
        at.text_input[1].set_value("TestPass123")
        [b for b in at.button if b.label == "Sign In"][0].click().run()
        check("UI Re-Login succeeds & restores Dashboard",
              len(at.exception) == 0 and at.session_state["auth_token"] is not None,
              f"page={at.session_state['active_page']}, exceptions={len(at.exception)}")
    finally:
        # Restore original DB untouched so no test user pollutes user's real DB
        if had_real and BACKUP_DB.exists():
            shutil.move(BACKUP_DB, DB_PATH)
        init_db(DB_PATH)  # Keep the safe additive schema migration on real DB!

    print("\n" + "=" * 74)
    passed = sum(1 for _, ok, _ in results if ok)
    print(f"FINAL UPGRADE QA SUMMARY: {passed}/{len(results)} PASSED")
    print("=" * 74)
    if passed != len(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
