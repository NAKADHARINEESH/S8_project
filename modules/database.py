"""Secure SQLite database layer with user isolation and safe schema migrations.

Key guarantees:
- Non-destructive ALTER TABLE migrations preserve all existing records.
- Every prediction & feedback query enforces authenticated user ownership (`user_id`).
- Raw database primary keys are kept internal; UI tables compute sequential
  per-user display numbers (1, 2, 3, ...).
- Parameterized SQL queries throughout to prevent SQL injection.
"""

import json
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from config import (
    CLASS_FAKE,
    CLASS_MISLEADING,
    CLASS_REAL,
    CLASS_UNVERIFIED,
    DB_PATH,
    VERDICT_FALSE,
    VERDICT_MISLEADING,
    VERDICT_TRUE,
    VERDICT_UNVERIFIED,
)

# Safe additive columns for upgrading legacy predictions tables
_PREDICTION_MIGRATION_COLUMNS = [
    ("user_id", "INTEGER REFERENCES users(id) ON DELETE CASCADE"),
    ("final_classification", f"TEXT DEFAULT '{CLASS_UNVERIFIED}'"),
    ("verification_verdict", f"TEXT DEFAULT '{VERDICT_UNVERIFIED}'"),
    ("verification_confidence", "REAL"),
    ("correct_information", "TEXT"),
    ("verification_explanation", "TEXT"),
    ("verification_sources_json", "TEXT"),
    ("claim_summary", "TEXT"),
    ("translated_claim", "TEXT"),
]

_FEEDBACK_MIGRATION_COLUMNS = [
    ("user_id", "INTEGER REFERENCES users(id) ON DELETE CASCADE"),
]


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Open a connection to SQLite with Row access and foreign keys enabled."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def _derive_legacy_classification(verdict: Optional[str]) -> str:
    """Map an existing verdict value to the 4-class final classification."""
    v = (verdict or "").upper()
    if v == VERDICT_TRUE:
        return CLASS_REAL
    if v == VERDICT_FALSE:
        return CLASS_FAKE
    if v == VERDICT_MISLEADING:
        return CLASS_MISLEADING
    return CLASS_UNVERIFIED


def init_db(db_path: Path = DB_PATH) -> None:
    """Create tables if missing and safely migrate existing schemas."""
    with closing(get_connection(db_path)) as conn:
        # 1. Users table
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'user',
                created_at TEXT NOT NULL,
                last_login_at TEXT
            );
            """
        )

        # 2. Persistent backend authentication sessions table
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS auth_sessions (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );
            """
        )

        # 3. Predictions / analyses table
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                news_text TEXT NOT NULL,
                detected_language TEXT NOT NULL,
                prediction_label TEXT NOT NULL,
                confidence_score REAL NOT NULL,
                risk_level TEXT NOT NULL,
                clickbait_score INTEGER NOT NULL,
                sentiment_label TEXT NOT NULL,
                analysis_notes TEXT NOT NULL,
                model_name TEXT NOT NULL,
                created_at TEXT NOT NULL,
                final_classification TEXT DEFAULT 'Unverified',
                verification_verdict TEXT DEFAULT 'UNVERIFIED',
                verification_confidence REAL,
                correct_information TEXT,
                verification_explanation TEXT,
                verification_sources_json TEXT,
                claim_summary TEXT,
                translated_claim TEXT,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );
            """
        )

        # Additive migration for existing legacy DBs (preserves ALL rows!)
        existing_pred_cols = {
            row[1] for row in conn.execute("PRAGMA table_info(predictions);").fetchall()
        }
        for col_name, col_type in _PREDICTION_MIGRATION_COLUMNS:
            if col_name not in existing_pred_cols:
                conn.execute(f"ALTER TABLE predictions ADD COLUMN {col_name} {col_type};")

        # Backfill final_classification only where NULL/empty
        rows_to_backfill = conn.execute(
            """
            SELECT id, verification_verdict
            FROM predictions
            WHERE final_classification IS NULL OR TRIM(final_classification) = '';
            """
        ).fetchall()
        for r in rows_to_backfill:
            conn.execute(
                "UPDATE predictions SET final_classification = ? WHERE id = ?;",
                (_derive_legacy_classification(r["verification_verdict"]), r["id"]),
            )

        # Helpful index for fast user-scoped queries
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_predictions_user_id ON predictions(user_id);"
        )

        # 4. Feedback table
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS user_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prediction_id INTEGER NOT NULL,
                user_id INTEGER,
                user_agreed TEXT NOT NULL,
                correct_label TEXT,
                comment TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (prediction_id) REFERENCES predictions(id)
                    ON DELETE CASCADE,
                FOREIGN KEY (user_id) REFERENCES users(id)
                    ON DELETE CASCADE
            );
            """
        )
        existing_fb_cols = {
            row[1] for row in conn.execute("PRAGMA table_info(user_feedback);").fetchall()
        }
        for col_name, col_type in _FEEDBACK_MIGRATION_COLUMNS:
            if col_name not in existing_fb_cols:
                conn.execute(f"ALTER TABLE user_feedback ADD COLUMN {col_name} {col_type};")

        conn.commit()


def save_prediction(
    news_text: str,
    detected_language: str,
    prediction_label: str,
    confidence_score: float,
    risk_level: str,
    clickbait_score: int,
    sentiment_label: str,
    analysis_notes: List[str],
    model_name: str,
    user_id: Optional[int] = None,
    final_classification: str = CLASS_UNVERIFIED,
    created_at: Optional[str] = None,
    verification_verdict: str = VERDICT_UNVERIFIED,
    verification_confidence: Optional[float] = None,
    correct_information: Optional[str] = None,
    verification_explanation: Optional[str] = None,
    verification_sources: Optional[List[Dict[str, object]]] = None,
    claim_summary: Optional[str] = None,
    translated_claim: Optional[str] = None,
    db_path: Path = DB_PATH,
) -> int:
    """Insert a completed analysis record associated with `user_id`."""
    init_db(db_path)
    timestamp = created_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    notes_text = " | ".join(analysis_notes)
    sources_json = json.dumps(verification_sources or [], ensure_ascii=False)

    with closing(get_connection(db_path)) as conn:
        cursor = conn.execute(
            """
            INSERT INTO predictions (
                user_id, news_text, detected_language, prediction_label,
                confidence_score, risk_level, clickbait_score,
                sentiment_label, analysis_notes, model_name, created_at,
                final_classification, verification_verdict, verification_confidence,
                correct_information, verification_explanation,
                verification_sources_json, claim_summary, translated_claim
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                int(user_id) if user_id is not None else None,
                news_text,
                detected_language,
                prediction_label,
                float(confidence_score),
                risk_level,
                int(clickbait_score),
                sentiment_label,
                notes_text,
                model_name,
                timestamp,
                final_classification or _derive_legacy_classification(verification_verdict),
                verification_verdict or VERDICT_UNVERIFIED,
                float(verification_confidence) if verification_confidence is not None else None,
                correct_information or "",
                verification_explanation or "",
                sources_json,
                claim_summary or "",
                translated_claim or "",
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def parse_sources_json(raw_json: Optional[str]) -> List[Dict[str, object]]:
    """Safely deserialize saved source links JSON."""
    if not raw_json:
        return []
    try:
        parsed = json.loads(raw_json)
        return parsed if isinstance(parsed, list) else []
    except (ValueError, TypeError):
        return []


def get_all_predictions(
    limit: Optional[int] = None,
    language: Optional[str] = None,
    label: Optional[str] = None,
    verdict: Optional[str] = None,
    classification: Optional[str] = None,
    search_text: Optional[str] = None,
    user_id: Optional[int] = None,
    db_path: Path = DB_PATH,
) -> List[Dict[str, object]]:
    """Fetch stored prediction records with backend ownership enforcement.

    When `user_id` is passed, ONLY rows owned by that user are returned.
    Each returned record also gets a `display_seq` starting from 1 for that user.
    """
    init_db(db_path)
    query = "SELECT * FROM predictions WHERE 1=1"
    params: List[object] = []

    if user_id is not None:
        query += " AND user_id = ?"
        params.append(int(user_id))
    if language and language != "All":
        query += " AND detected_language = ?"
        params.append(language)
    if label and label != "All":
        query += " AND prediction_label = ?"
        params.append(label)
    if verdict and verdict != "All":
        query += " AND COALESCE(verification_verdict, 'UNVERIFIED') = ?"
        params.append(verdict)
    if classification and classification != "All":
        query += " AND COALESCE(final_classification, 'Unverified') = ?"
        params.append(classification)
    if search_text and search_text.strip():
        escaped = (
            search_text.strip()
            .replace("\\", "\\\\")
            .replace("%", "\\%")
            .replace("_", "\\_")
        )
        query += " AND news_text LIKE ? ESCAPE '\\'"
        params.append(f"%{escaped}%")

    # Ascending first to assign stable sequential per-user numbers 1, 2, 3, ...
    query += " ORDER BY id ASC"
    with closing(get_connection(db_path)) as conn:
        rows = [dict(row) for row in conn.execute(query, params).fetchall()]

    for seq_idx, row in enumerate(rows, start=1):
        row["display_seq"] = seq_idx
        if not row.get("final_classification"):
            row["final_classification"] = _derive_legacy_classification(
                row.get("verification_verdict")
            )

    # Display newest first while preserving each user's 1..N numbering
    rows.reverse()
    if limit is not None:
        rows = rows[: int(limit)]
    return rows


def get_prediction_by_id(
    prediction_id: int,
    user_id: Optional[int] = None,
    db_path: Path = DB_PATH,
) -> Optional[Dict[str, object]]:
    """Return a single prediction record enforcing `user_id` ownership if given."""
    init_db(db_path)
    with closing(get_connection(db_path)) as conn:
        if user_id is not None:
            row = conn.execute(
                "SELECT * FROM predictions WHERE id = ? AND user_id = ?;",
                (int(prediction_id), int(user_id)),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT * FROM predictions WHERE id = ?;", (int(prediction_id),)
            ).fetchone()
    return dict(row) if row else None


def delete_prediction(
    prediction_id: int,
    user_id: Optional[int] = None,
    db_path: Path = DB_PATH,
) -> bool:
    """Delete a prediction record (enforcing `user_id` ownership if given)."""
    init_db(db_path)
    with closing(get_connection(db_path)) as conn:
        if user_id is not None:
            cursor = conn.execute(
                "DELETE FROM predictions WHERE id = ? AND user_id = ?;",
                (int(prediction_id), int(user_id)),
            )
        else:
            cursor = conn.execute(
                "DELETE FROM predictions WHERE id = ?;", (int(prediction_id),)
            )
        conn.commit()
        return cursor.rowcount > 0


def save_feedback(
    prediction_id: int,
    user_agreed: str,
    correct_label: Optional[str] = None,
    comment: Optional[str] = None,
    user_id: Optional[int] = None,
    db_path: Path = DB_PATH,
) -> int:
    """Save user feedback after verifying ownership of `prediction_id`."""
    init_db(db_path)
    if user_id is not None:
        owned = get_prediction_by_id(prediction_id, user_id=user_id, db_path=db_path)
        if not owned:
            raise PermissionError("Unauthorized: cannot submit feedback for another user's record.")

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with closing(get_connection(db_path)) as conn:
        cursor = conn.execute(
            """
            INSERT INTO user_feedback (
                prediction_id, user_id, user_agreed, correct_label, comment, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?);
            """,
            (
                int(prediction_id),
                int(user_id) if user_id is not None else None,
                user_agreed,
                correct_label,
                comment,
                timestamp,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def get_statistics(
    user_id: Optional[int] = None,
    db_path: Path = DB_PATH,
) -> Dict[str, object]:
    """Compute real database summary statistics scoped strictly to `user_id`."""
    init_db(db_path)
    where_clause = "WHERE user_id = ?" if user_id is not None else ""
    params: tuple = (int(user_id),) if user_id is not None else ()

    with closing(get_connection(db_path)) as conn:
        total = conn.execute(
            f"SELECT COUNT(*) FROM predictions {where_clause};", params
        ).fetchone()[0]

        and_prefix = f"{where_clause} AND" if where_clause else "WHERE"
        ai_fake_count = conn.execute(
            f"SELECT COUNT(*) FROM predictions {and_prefix} prediction_label = 'Fake';",
            params,
        ).fetchone()[0]
        ai_real_count = conn.execute(
            f"SELECT COUNT(*) FROM predictions {and_prefix} prediction_label = 'Real';",
            params,
        ).fetchone()[0]
        avg_conf = conn.execute(
            f"SELECT AVG(confidence_score) FROM predictions {where_clause};", params
        ).fetchone()[0]

        by_class_rows = conn.execute(
            f"""
            SELECT COALESCE(final_classification, 'Unverified') AS cls, COUNT(*) AS count
            FROM predictions {where_clause}
            GROUP BY cls;
            """,
            params,
        ).fetchall()

        by_language_rows = conn.execute(
            f"""
            SELECT detected_language, COUNT(*) AS count
            FROM predictions {where_clause}
            GROUP BY detected_language
            ORDER BY count DESC;
            """,
            params,
        ).fetchall()

        by_risk_rows = conn.execute(
            f"""
            SELECT risk_level, COUNT(*) AS count
            FROM predictions {where_clause}
            GROUP BY risk_level;
            """,
            params,
        ).fetchall()

        by_verdict_rows = conn.execute(
            f"""
            SELECT COALESCE(verification_verdict, 'UNVERIFIED') AS verdict, COUNT(*) AS count
            FROM predictions {where_clause}
            GROUP BY verdict;
            """,
            params,
        ).fetchall()

    by_classification = {row["cls"]: row["count"] for row in by_class_rows}
    return {
        "total_checks": total,
        "fake_count": ai_fake_count,
        "real_count": ai_real_count,
        "class_real_count": by_classification.get(CLASS_REAL, 0),
        "class_fake_count": by_classification.get(CLASS_FAKE, 0),
        "class_misleading_count": by_classification.get(CLASS_MISLEADING, 0),
        "class_unverified_count": by_classification.get(CLASS_UNVERIFIED, 0),
        "by_classification": by_classification,
        "average_confidence": round(avg_conf, 1) if avg_conf is not None else 0.0,
        "by_language": {row["detected_language"]: row["count"] for row in by_language_rows},
        "by_risk": {row["risk_level"]: row["count"] for row in by_risk_rows},
        "by_verdict": {row["verdict"]: row["count"] for row in by_verdict_rows},
    }


def count_unassigned_legacy_records(db_path: Path = DB_PATH) -> int:
    """Count pre-authentication records kept safely with user_id IS NULL."""
    init_db(db_path)
    with closing(get_connection(db_path)) as conn:
        return int(
            conn.execute("SELECT COUNT(*) FROM predictions WHERE user_id IS NULL;").fetchone()[0]
        )
