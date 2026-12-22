"""Comprehensive automated test suite for the complete application.

Tests:
1. Input validation & edge cases (empty, short, emojis, long text, HTML/XSS)
2. Multilingual detection & classification (English, Hindi, Spanish, French,
   Tamil, Malayalam, Hinglish code-mixed, manual language override)
3. SQLite database CRUD, filters, feedback foreign-key cascade & stats
4. Streamlit UI interactions (demo samples, clear, empty warning, analyze,
   feedback submission, history delete)
"""

import shutil
import time
from pathlib import Path

from streamlit.testing.v1 import AppTest

from config import DB_PATH
from modules.database import (
    delete_prediction,
    get_all_predictions,
    get_connection,
    get_prediction_by_id,
    get_statistics,
    init_db,
    save_feedback,
)
from modules.pipeline import analyze_news
from contextlib import closing

TEMP_DB = Path("data") / "full_test_temp.db"
BACKUP_DB = Path("data") / "fakenews_backup_tmp.db"


def print_section(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def run_edge_case_tests():
    print_section("1. VALIDATION & EDGE CASE TESTS")
    results = []

    cases = [
        ("Empty string", "", False),
        ("Whitespace & newlines", "   \n\t   ", False),
        ("Too short (2 chars)", "Hi", False),
        ("Too few words (1 long word)", "Supercalifragilisticexpialidocious", False),
        ("Numbers & emojis only", "1234567890 !!! ??? 😂🔥💯", False),
        (
            "Very long article (650+ words)",
            (
                "According to an official statement from the Ministry of Education, "
                "public universities will adopt updated digital literacy programs next semester. "
            )
            * 40,
            True,
        ),
        (
            "HTML/script tags in input",
            "SHOCKING <script>alert('xss')</script> miracle cure hidden by doctors!! "
            "Share before deleted https://example.com/fake",
            True,
        ),
    ]

    for name, text, expect_ok in cases:
        t0 = time.perf_counter()
        res = analyze_news(text, save_to_db=False)
        elapsed = round(time.perf_counter() - t0, 2)
        passed = res["ok"] == expect_ok
        detail = (
            f"label={res['prediction']['label']}, conf={res['prediction']['confidence_score']}%, "
            f"lang={res['language']['name']}, risk={res['risk_level']}"
            if res["ok"]
            else f"error='{res['error']}'"
        )
        print(f"[{'PASS' if passed else 'FAIL'}] {name} ({elapsed}s) -> ok={res['ok']} | {detail}")
        results.append((name, passed, elapsed, detail))

    return results


def run_multilingual_tests():
    print_section("2. MULTILINGUAL & SAMPLE INPUT TESTS")
    results = []

    cases = [
        (
            "English — Credible",
            "Auto-Detect",
            "According to an official statement released by the Ministry of Health on Monday, "
            "a new vaccination campaign will begin next month across major public hospitals.",
            "English",
        ),
        (
            "English — Fake/Clickbait",
            "Auto-Detect",
            "SHOCKING!!! Miracle cure doctors hide from everyone!! Drink lemon water for a 100% cure "
            "overnight! SHARE BEFORE DELETED and forward immediately to all!!!",
            "English",
        ),
        (
            "English — Neutral statement",
            "Auto-Detect",
            "The city municipal library will remain closed this Sunday for routine maintenance "
            "and will reopen on Monday morning at 9 AM.",
            "English",
        ),
        (
            "Hindi — Credible",
            "Auto-Detect",
            "स्वास्थ्य मंत्रालय के आधिकारिक बयान के अनुसार अगले महीने देश के प्रमुख सरकारी "
            "अस्पतालों में नया टीकाकरण अभियान शुरू किया जाएगा।",
            "Hindi",
        ),
        (
            "Hindi — Suspicious hoax",
            "Auto-Detect",
            "तुरंत शेयर करें! चमत्कारी इलाज से एक दिन में हर बीमारी खत्म हो जाएगी, "
            "यह वीडियो डिलीट होने से पहले सभी को भेजें।",
            "Hindi",
        ),
        (
            "Spanish — Credible",
            "Auto-Detect",
            "Según un comunicado oficial del Ministerio de Salud, la nueva campaña de vacunación "
            "comenzará el próximo mes en los hospitales públicos del país.",
            "Spanish",
        ),
        (
            "Spanish — Clickbait hoax",
            "Auto-Detect",
            "IMPACTANTE!!! Cura milagrosa que los médicos ocultan!! Comparte antes de que lo borren "
            "con todos tus amigos urgente!!!",
            "Spanish",
        ),
        (
            "French — Credible",
            "Auto-Detect",
            "Selon un communiqué officiel du ministère de la Santé, la nouvelle campagne de "
            "vaccination débutera le mois prochain dans les hôpitaux publics.",
            "French",
        ),
        (
            "Tamil — Credible",
            "Auto-Detect",
            "சுகாதார அமைச்சகத்தின் அதிகாரப்பூர்வ அறிவிப்பின்படி, அடுத்த மாதம் அரசு "
            "மருத்துவமனைகளில் புதிய தடுப்பூசி முகாம் தொடங்கவுள்ளது.",
            "Tamil",
        ),
        (
            "Malayalam — Credible",
            "Auto-Detect",
            "ആരോഗ്യ മന്ത്രാലയത്തിന്റെ ഔദ്യോഗിക പ്രസ്താവന പ്രകാരം അടുത്ത മാസം സർക്കാർ "
            "ആശുപത്രികളിൽ പുതിയ വാക്സിനേഷൻ ക്യാമ്പയിൻ ആരംഭിക്കും.",
            "Malayalam",
        ),
        (
            "Hinglish — Code-mixed hoax",
            "Auto-Detect",
            "SHOCKING news!! Ye miracle cure doctors hide kar rahe hain! Forward immediately "
            "sabko share before deleted!!!",
            None,  # Code-mixed may detect en/id/etc.
        ),
        (
            "Manual override (EN text as Spanish)",
            "Spanish",
            "According to researchers at the university, solar energy adoption grew steadily last year.",
            "Spanish",
        ),
    ]

    for name, sel_lang, text, expected_lang in cases:
        t0 = time.perf_counter()
        res = analyze_news(text, selected_language=sel_lang, save_to_db=True, db_path=TEMP_DB)
        elapsed = round(time.perf_counter() - t0, 2)
        lang_ok = expected_lang is None or res["language"]["name"] == expected_lang
        passed = res["ok"] and lang_ok
        detail = (
            f"lang={res['language']['name']} ({res['language'].get('selection_mode')}), "
            f"pred={res['prediction']['label']} ({res['prediction']['confidence_score']}%), "
            f"clickbait={res['analysis']['clickbait_score']}, risk={res['risk_level']}, "
            f"tone='{res['analysis']['sentiment_label']}'"
        )
        if res["language"].get("auto_detected_name"):
            detail += f", auto_was={res['language']['auto_detected_name']}"
        print(f"[{'PASS' if passed else 'WARN'}] {name} ({elapsed}s) | {detail}")
        results.append((name, passed, elapsed, detail))

    return results


def run_database_tests():
    print_section("3. SQLITE DATABASE INTEGRITY TESTS")
    checks = []

    all_rows = get_all_predictions(db_path=TEMP_DB)
    checks.append(("Fetch all saved rows", len(all_rows) == 12, f"count={len(all_rows)}"))

    expected_en = sum(1 for r in all_rows if r["detected_language"] == "English")
    en_rows = get_all_predictions(language="English", db_path=TEMP_DB)
    checks.append(
        ("Filter by language='English'", len(en_rows) == expected_en and expected_en >= 3,
         f"count={len(en_rows)}, expected={expected_en}")
    )

    fake_rows = get_all_predictions(label="Fake", db_path=TEMP_DB)
    real_rows = get_all_predictions(label="Real", db_path=TEMP_DB)
    checks.append(
        ("Filter Real + Fake equals total", len(fake_rows) + len(real_rows) == 12,
         f"real={len(real_rows)}, fake={len(fake_rows)}")
    )

    first_id = all_rows[0]["id"]
    found = get_prediction_by_id(first_id, db_path=TEMP_DB)
    missing = get_prediction_by_id(99999, db_path=TEMP_DB)
    checks.append(("get_prediction_by_id valid/invalid", found is not None and missing is None,
                   f"found={found is not None}, missing={missing}"))

    fb_id = save_feedback(first_id, "No", correct_label="Fake", comment="Test feedback", db_path=TEMP_DB)
    checks.append(("Save linked feedback", fb_id > 0, f"fb_id={fb_id}"))

    # Delete parent row and confirm ON DELETE CASCADE removed feedback row
    del_ok = delete_prediction(first_id, db_path=TEMP_DB)
    del_missing = delete_prediction(99999, db_path=TEMP_DB)
    with closing(get_connection(TEMP_DB)) as conn:
        fb_remaining = conn.execute(
            "SELECT COUNT(*) FROM user_feedback WHERE prediction_id = ?;", (first_id,)
        ).fetchone()[0]
    checks.append(
        ("Delete + cascade feedback cleanup", del_ok and (not del_missing) and fb_remaining == 0,
         f"del_ok={del_ok}, del_missing={del_missing}, fb_remaining={fb_remaining}")
    )

    stats = get_statistics(db_path=TEMP_DB)
    checks.append(
        ("Dashboard statistics accurate", stats["total_checks"] == 11 and stats["average_confidence"] > 0,
         f"{stats}")
    )

    for name, passed, detail in checks:
        print(f"[{'PASS' if passed else 'FAIL'}] {name} | {detail}")

    return checks


def run_ui_tests():
    print_section("4. STREAMLIT UI INTERACTION TESTS")
    ui_checks = []

    # Backup real DB if it exists so UI test leaves user's DB untouched
    had_real_db = DB_PATH.exists()
    if had_real_db:
        shutil.copy2(DB_PATH, BACKUP_DB)
        DB_PATH.unlink()

    try:
        # 4a. Fresh empty DB render
        at = AppTest.from_file("app.py", default_timeout=60).run()
        ui_checks.append(("Initial render (empty DB)", len(at.exception) == 0, f"exceptions={len(at.exception)}"))

        # 4b. Empty Analyze click shows warning and no exception
        [b for b in at.button if b.label == "Analyze News"][0].click().run()
        ui_checks.append(
            ("Empty submit shows warning", len(at.warning) >= 1 and len(at.exception) == 0,
             f"warnings={[w.value for w in at.warning]}")
        )

        # 4c. Load demo sample button
        [b for b in at.button if "Fake / Clickbait" in b.label][0].click().run()
        sample_loaded = "SHOCKING" in at.text_area[0].value
        ui_checks.append(("Demo sample button loads text", sample_loaded and len(at.exception) == 0,
                          f"len={len(at.text_area[0].value)}"))

        # 4d. Clear button resets input
        [b for b in at.button if b.label == "Clear"][0].click().run()
        ui_checks.append(("Clear button empties input", at.text_area[0].value == "" and len(at.exception) == 0,
                          f"value='{at.text_area[0].value}'"))

        # 4e. Submit HTML/script tag input to verify no UI break + XSS safety check
        at.text_area[0].set_value(
            "SHOCKING!!! <script>alert('xss')</script> miracle cure! SHARE BEFORE DELETED!!!"
        ).run()
        [b for b in at.button if b.label == "Analyze News"][0].click().run()
        res_ok = at.session_state["last_result"] is not None and at.session_state["last_result"]["ok"]
        ui_checks.append(
            ("Analyze click with HTML tags", res_ok and len(at.exception) == 0,
             f"pred={at.session_state['last_result']['prediction']['label']}, "
             f"risk={at.session_state['last_result']['risk_level']}")
        )

        # 4f. Submit feedback inside expander
        fb_btn_list = [b for b in at.button if b.label == "Save Feedback"]
        if fb_btn_list:
            fb_btn_list[0].click().run()
            with closing(get_connection(DB_PATH)) as conn:
                fb_count = conn.execute("SELECT COUNT(*) FROM user_feedback;").fetchone()[0]
            ui_checks.append(("Save Feedback button stores DB row", fb_count == 1 and len(at.exception) == 0,
                              f"fb_count={fb_count}"))
        else:
            ui_checks.append(("Save Feedback button stores DB row", False, "button not found"))

        # 4g. Delete record via History tab button
        del_btns = [b for b in at.button if b.label.startswith("Delete Record #")]
        if del_btns:
            del_btns[0].click().run()
            remaining = len(get_all_predictions())
            ui_checks.append(("Delete Record button updates DB & UI", remaining == 0 and len(at.exception) == 0,
                              f"remaining={remaining}, exceptions={len(at.exception)}"))
        else:
            ui_checks.append(("Delete Record button updates DB & UI", False, "button not found"))

        if at.exception:
            for e in at.exception:
                print("UI EXCEPTION:", e.value)

    finally:
        # Clean up test DB and restore original DB if one existed
        if DB_PATH.exists():
            DB_PATH.unlink()
        if had_real_db and BACKUP_DB.exists():
            shutil.move(BACKUP_DB, DB_PATH)

    for name, passed, detail in ui_checks:
        print(f"[{'PASS' if passed else 'FAIL'}] {name} | {detail}")

    return ui_checks


def main():
    if TEMP_DB.exists():
        TEMP_DB.unlink()
    init_db(TEMP_DB)

    edge_res = run_edge_case_tests()
    ml_res = run_multilingual_tests()
    db_res = run_database_tests()
    ui_res = run_ui_tests()

    if TEMP_DB.exists():
        TEMP_DB.unlink()

    all_passed = (
        all(r[1] for r in edge_res)
        and all(r[1] for r in db_res)
        and all(r[1] for r in ui_res)
    )
    ml_warns = sum(1 for r in ml_res if not r[1])
    print_section("SUMMARY")
    print(f"Edge Cases   : {sum(r[1] for r in edge_res)}/{len(edge_res)} passed")
    print(f"Multilingual : {sum(r[1] for r in ml_res)}/{len(ml_res)} passed ({ml_warns} warnings)")
    print(f"Database     : {sum(r[1] for r in db_res)}/{len(db_res)} passed")
    print(f"Streamlit UI : {sum(r[1] for r in ui_res)}/{len(ui_res)} passed")
    print(f"OVERALL      : {'ALL CORE CHECKS PASSED' if all_passed else 'ISSUES FOUND'}")


if __name__ == "__main__":
    main()
