"""Genuine backend authentication & session management module.

Security practices used:
- Passwords hashed with Python's built-in memory-hard `hashlib.scrypt`
  with a unique 16-byte random salt per user.
- Constant-time hash comparison via `hmac.compare_digest`.
- Cryptographically random session tokens (`secrets.token_urlsafe(32)`),
  stored ONLY as SHA-256 hashes inside SQLite `auth_sessions`.
- Automatic session expiration handling (`SESSION_TTL_HOURS`).
- Case-insensitive duplicate email prevention.
- Parameterized SQL queries throughout.
"""

import hashlib
import hmac
import re
import secrets
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Optional, Tuple

from config import DB_PATH, MIN_PASSWORD_LENGTH, SESSION_TTL_HOURS
from modules.database import get_connection, init_db

_EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")

# scrypt parameters (balanced security + fast enough for CPU demo servers)
_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32


def hash_password(password: str) -> str:
    """Hash a plaintext password using scrypt with a unique random salt."""
    salt = secrets.token_bytes(16)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
    )
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt.hex()}${derived.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored scrypt hash in constant time."""
    try:
        scheme, n_s, r_s, p_s, salt_hex, hash_hex = stored_hash.split("$")
        if scheme != "scrypt":
            return False
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
        derived = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=int(n_s),
            r=int(r_s),
            p=int(p_s),
            dklen=len(expected),
        )
        return hmac.compare_digest(derived, expected)
    except Exception:
        return False


def _hash_token(raw_token: str) -> str:
    """Store only SHA-256 hash of session tokens in SQLite."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def validate_email(email: str) -> Tuple[bool, str]:
    cleaned = (email or "").strip().lower()
    if not cleaned:
        return False, "Email address is required."
    if not _EMAIL_REGEX.match(cleaned):
        return False, "Please enter a valid email address (e.g., name@example.com)."
    return True, cleaned


def validate_password(password: str) -> Tuple[bool, str]:
    if not password:
        return False, "Password is required."
    if len(password) < MIN_PASSWORD_LENGTH:
        return (
            False,
            f"Password must be at least {MIN_PASSWORD_LENGTH} characters long.",
        )
    if not any(ch.isalpha() for ch in password):
        return False, "Password must contain at least one letter."
    if not any(ch.isdigit() for ch in password):
        return False, "Password must contain at least one number."
    return True, ""


def register_user(
    full_name: str,
    email: str,
    password: str,
    confirm_password: str,
    db_path: Path = DB_PATH,
) -> Dict[str, object]:
    """Register a new user account with full validation and hashed password."""
    init_db(db_path)

    name_clean = re.sub(r"\s+", " ", (full_name or "").strip())
    if len(name_clean) < 2:
        return {"ok": False, "error": "Please enter your full name (at least 2 characters)."}
    if len(name_clean) > 80:
        return {"ok": False, "error": "Full name must be 80 characters or fewer."}

    email_ok, email_or_err = validate_email(email)
    if not email_ok:
        return {"ok": False, "error": email_or_err}
    email_clean = email_or_err

    pwd_ok, pwd_err = validate_password(password)
    if not pwd_ok:
        return {"ok": False, "error": pwd_err}

    if password != confirm_password:
        return {"ok": False, "error": "Passwords do not match. Please re-enter carefully."}

    pw_hash = hash_password(password)
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    try:
        with closing(get_connection(db_path)) as conn:
            cursor = conn.execute(
                """
                INSERT INTO users (full_name, email, password_hash, role, created_at)
                VALUES (?, ?, ?, 'user', ?);
                """,
                (name_clean, email_clean, pw_hash, created_at),
            )
            conn.commit()
            user_id = int(cursor.lastrowid)
    except sqlite3.IntegrityError:
        return {
            "ok": False,
            "error": "An account with this email already exists. Please log in instead.",
        }

    return {
        "ok": True,
        "user": {
            "id": user_id,
            "full_name": name_clean,
            "email": email_clean,
            "role": "user",
            "created_at": created_at,
        },
    }


def authenticate_user(
    email: str,
    password: str,
    db_path: Path = DB_PATH,
) -> Dict[str, object]:
    """Verify login credentials and create a persistent backend session token."""
    init_db(db_path)

    email_ok, email_or_err = validate_email(email)
    if not email_ok:
        return {"ok": False, "error": email_or_err}
    if not password:
        return {"ok": False, "error": "Please enter your password."}

    with closing(get_connection(db_path)) as conn:
        row = conn.execute(
            "SELECT id, full_name, email, password_hash, role, created_at FROM users WHERE email = ?;",
            (email_or_err,),
        ).fetchone()

        if not row or not verify_password(password, str(row["password_hash"])):
            return {"ok": False, "error": "Invalid email address or password."}

        now = datetime.now()
        now_str = now.strftime("%Y-%m-%d %H:%M:%S")
        expires_str = (now + timedelta(hours=SESSION_TTL_HOURS)).strftime("%Y-%m-%d %H:%M:%S")
        raw_token = secrets.token_urlsafe(32)
        tok_hash = _hash_token(raw_token)

        # Clean up expired sessions opportunistically
        conn.execute("DELETE FROM auth_sessions WHERE expires_at <= ?;", (now_str,))
        conn.execute(
            """
            INSERT INTO auth_sessions (token_hash, user_id, created_at, expires_at)
            VALUES (?, ?, ?, ?);
            """,
            (tok_hash, int(row["id"]), now_str, expires_str),
        )
        conn.execute(
            "UPDATE users SET last_login_at = ? WHERE id = ?;",
            (now_str, int(row["id"])),
        )
        conn.commit()

    return {
        "ok": True,
        "session_token": raw_token,
        "expires_at": expires_str,
        "user": {
            "id": int(row["id"]),
            "full_name": str(row["full_name"]),
            "email": str(row["email"]),
            "role": str(row["role"]),
            "created_at": str(row["created_at"]),
            "last_login_at": now_str,
        },
    }


def validate_session(
    raw_token: Optional[str],
    db_path: Path = DB_PATH,
) -> Optional[Dict[str, object]]:
    """Validate a session token against SQLite and return the user dict, or None."""
    if not raw_token:
        return None
    init_db(db_path)

    tok_hash = _hash_token(raw_token)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with closing(get_connection(db_path)) as conn:
        row = conn.execute(
            """
            SELECT u.id, u.full_name, u.email, u.role, u.created_at, u.last_login_at, s.expires_at
            FROM auth_sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token_hash = ?;
            """,
            (tok_hash,),
        ).fetchone()

        if not row:
            return None

        if str(row["expires_at"]) <= now_str:
            conn.execute("DELETE FROM auth_sessions WHERE token_hash = ?;", (tok_hash,))
            conn.commit()
            return None

    return {
        "id": int(row["id"]),
        "full_name": str(row["full_name"]),
        "email": str(row["email"]),
        "role": str(row["role"]),
        "created_at": str(row["created_at"]),
        "last_login_at": row["last_login_at"],
        "expires_at": str(row["expires_at"]),
    }


def logout_session(raw_token: Optional[str], db_path: Path = DB_PATH) -> None:
    """Revoke a session token from SQLite immediately."""
    if not raw_token:
        return
    init_db(db_path)
    tok_hash = _hash_token(raw_token)
    with closing(get_connection(db_path)) as conn:
        conn.execute("DELETE FROM auth_sessions WHERE token_hash = ?;", (tok_hash,))
        conn.commit()
