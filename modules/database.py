"""SQLite database layer for storing analysis history and user feedback."""

import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from config import DB_PATH


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Open a connection to the SQLite database file with Row dict access."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    """Create the database tables if they do not already exist."""
    with closing(get_connection(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                news_text TEXT NOT NULL,
                detected_language TEXT NOT NULL,
                prediction_label TEXT NOT NULL,
                confidence_score REAL NOT NULL,
                risk_level TEXT NOT NULL,
                clickbait_score INTEGER NOT NULL,
                sentiment_label TEXT NOT NULL,
                analysis_notes TEXT NOT NULL,
                model_name TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS user_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prediction_id INTEGER NOT NULL,
                user_agreed TEXT NOT NULL,
                correct_label TEXT,
                comment TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (prediction_id) REFERENCES predictions(id)
                    ON DELETE CASCADE
            );
            """
        )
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
    created_at: Optional[str] = None,
    db_path: Path = DB_PATH,
) -> int:
    """Insert a completed news analysis record and return its new row ID."""
    init_db(db_path)
    timestamp = created_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    notes_text = " | ".join(analysis_notes)

    with closing(get_connection(db_path)) as conn:
        cursor = conn.execute(
            """
            INSERT INTO predictions (
                news_text, detected_language, prediction_label,
                confidence_score, risk_level, clickbait_score,
                sentiment_label, analysis_notes, model_name, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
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
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def get_all_predictions(
    limit: Optional[int] = None,
    language: Optional[str] = None,
    label: Optional[str] = None,
    db_path: Path = DB_PATH,
) -> List[Dict[str, object]]:
    """Fetch stored prediction records, newest first, with optional filters."""
    init_db(db_path)
    query = "SELECT * FROM predictions WHERE 1=1"
    params: List[object] = []

    if language and language != "All":
        query += " AND detected_language = ?"
        params.append(language)
    if label and label != "All":
        query += " AND prediction_label = ?"
        params.append(label)

    query += " ORDER BY id DESC"
    if limit is not None:
        query += " LIMIT ?"
        params.append(int(limit))

    with closing(get_connection(db_path)) as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(row) for row in rows]


def get_prediction_by_id(
    prediction_id: int,
    db_path: Path = DB_PATH,
) -> Optional[Dict[str, object]]:
    """Return a single prediction record by ID, or None if not found."""
    init_db(db_path)
    with closing(get_connection(db_path)) as conn:
        row = conn.execute(
            "SELECT * FROM predictions WHERE id = ?;", (prediction_id,)
        ).fetchone()
    return dict(row) if row else None


def delete_prediction(prediction_id: int, db_path: Path = DB_PATH) -> bool:
    """Delete a prediction record (and linked feedback). Returns True if deleted."""
    init_db(db_path)
    with closing(get_connection(db_path)) as conn:
        cursor = conn.execute(
            "DELETE FROM predictions WHERE id = ?;", (prediction_id,)
        )
        conn.commit()
        return cursor.rowcount > 0


def save_feedback(
    prediction_id: int,
    user_agreed: str,
    correct_label: Optional[str] = None,
    comment: Optional[str] = None,
    db_path: Path = DB_PATH,
) -> int:
    """Save user feedback linked to a prediction record and return its ID."""
    init_db(db_path)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with closing(get_connection(db_path)) as conn:
        cursor = conn.execute(
            """
            INSERT INTO user_feedback (
                prediction_id, user_agreed, correct_label, comment, created_at
            )
            VALUES (?, ?, ?, ?, ?);
            """,
            (prediction_id, user_agreed, correct_label, comment, timestamp),
        )
        conn.commit()
        return int(cursor.lastrowid)


def get_statistics(db_path: Path = DB_PATH) -> Dict[str, object]:
    """Return summary metrics for the Analytics Dashboard."""
    init_db(db_path)
    with closing(get_connection(db_path)) as conn:
        total = conn.execute("SELECT COUNT(*) FROM predictions;").fetchone()[0]
        fake_count = conn.execute(
            "SELECT COUNT(*) FROM predictions WHERE prediction_label = 'Fake';"
        ).fetchone()[0]
        real_count = conn.execute(
            "SELECT COUNT(*) FROM predictions WHERE prediction_label = 'Real';"
        ).fetchone()[0]
        avg_conf = conn.execute(
            "SELECT AVG(confidence_score) FROM predictions;"
        ).fetchone()[0]

        by_language_rows = conn.execute(
            """
            SELECT detected_language, COUNT(*) AS count
            FROM predictions
            GROUP BY detected_language
            ORDER BY count DESC;
            """
        ).fetchall()

        by_risk_rows = conn.execute(
            """
            SELECT risk_level, COUNT(*) AS count
            FROM predictions
            GROUP BY risk_level;
            """
        ).fetchall()

    return {
        "total_checks": total,
        "fake_count": fake_count,
        "real_count": real_count,
        "average_confidence": round(avg_conf, 1) if avg_conf is not None else 0.0,
        "by_language": {row["detected_language"]: row["count"] for row in by_language_rows},
        "by_risk": {row["risk_level"]: row["count"] for row in by_risk_rows},
    }
