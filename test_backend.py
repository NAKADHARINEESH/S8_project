"""Quick command-line test script for the Fake News Detection backend.

Run from the project folder after activating the virtual environment:
    python test_backend.py
"""

from pathlib import Path

from modules.database import (
    delete_prediction,
    get_all_predictions,
    get_statistics,
    save_feedback,
)
from modules.pipeline import analyze_news

TEST_DB_PATH = Path("data") / "test_temp.db"

SAMPLE_CASES = [
    (
        "Credible English news",
        "According to an official statement released by the Ministry of Health on Monday, "
        "a new vaccination campaign will begin next month across major government hospitals. "
        "Researchers confirmed the schedule in a report published at https://example.org/report.",
    ),
    (
        "Suspicious English clickbait",
        "SHOCKING!!! Miracle cure doctors hide from the public!! "
        "Drink warm lemon water to get a 100% cure overnight! "
        "SHARE BEFORE DELETED and forward immediately to everyone you know!!!",
    ),
    (
        "Hindi sample message",
        "तुरंत शेयर करें! चमत्कारी इलाज से एक दिन में हर बीमारी खत्म हो जाएगी, "
        "यह वीडियो डिलीट होने से पहले सभी को भेजें।",
    ),
    (
        "Spanish credible sample",
        "Según un comunicado oficial del Ministerio de Salud, la nueva campaña de "
        "vacunación comenzará el próximo mes en los hospitales públicos del país.",
    ),
]


def main() -> None:
    print("=" * 65)
    print("TESTING BACKEND VALIDATION")
    print("=" * 65)
    empty_res = analyze_news("   ", save_to_db=False)
    print("Empty input:", empty_res)
    short_res = analyze_news("Hi there", save_to_db=False)
    print("Short input:", short_res)
    assert not empty_res["ok"] and not short_res["ok"]

    print("\n" + "=" * 65)
    print("TESTING FULL MULTILINGUAL PIPELINE (first run downloads model)")
    print("=" * 65)
    if TEST_DB_PATH.exists():
        TEST_DB_PATH.unlink()

    saved_ids = []
    for title, text in SAMPLE_CASES:
        print(f"\n--- {title} ---")
        result = analyze_news(text, save_to_db=True, db_path=TEST_DB_PATH)
        assert result["ok"], f"Unexpected failure: {result}"
        saved_ids.append(result["id"])

        lang = result["language"]
        pred = result["prediction"]
        analysis = result["analysis"]

        print(f"DB ID       : {result['id']}")
        print(f"Language    : {lang['name']} ({lang['code']}, {lang['confidence']}%)")
        print(
            f"Prediction  : {pred['label']} ({pred['confidence_score']}% confident) "
            f"[Real: {pred['real_probability']}%, Fake: {pred['fake_probability']}%]"
        )
        print(f"Risk Level  : {result['risk_level']}")
        print(f"Clickbait   : {analysis['clickbait_score']}/100 | Tone: {analysis['sentiment_label']}")
        print(f"Model Mode  : {pred['model_mode']} ({pred['model_name']})")
        for note in analysis["notes"]:
            print(f"  - {note}")

    print("\n" + "=" * 65)
    print("TESTING SQLITE HISTORY, FEEDBACK & DELETE")
    print("=" * 65)
    rows = get_all_predictions(db_path=TEST_DB_PATH)
    print(f"Total saved rows : {len(rows)}")
    assert len(rows) == len(SAMPLE_CASES)

    fb_id = save_feedback(saved_ids[0], "Yes", comment="Looks accurate", db_path=TEST_DB_PATH)
    print(f"Saved feedback ID: {fb_id}")

    stats = get_statistics(db_path=TEST_DB_PATH)
    print("Dashboard stats  :", stats)

    deleted = delete_prediction(saved_ids[-1], db_path=TEST_DB_PATH)
    print(f"Deleted row {saved_ids[-1]}   : {deleted}")
    assert deleted and len(get_all_predictions(db_path=TEST_DB_PATH)) == len(SAMPLE_CASES) - 1

    # Clean up temporary test database
    if TEST_DB_PATH.exists():
        TEST_DB_PATH.unlink()

    print("\nALL BACKEND TESTS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
