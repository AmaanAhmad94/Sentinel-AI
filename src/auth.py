import hashlib
import hmac
import os
import secrets
import sqlite3
from datetime import datetime
from pathlib import Path

DB_PATH = Path("sentinel_users.db")
PBKDF2_ITERATIONS = 120_000


def get_database_url() -> str | None:
    """Read DATABASE_URL from .env / environment or Streamlit Secrets."""
    url = os.getenv("DATABASE_URL")
    if url:
        return url.strip()
    try:
        import streamlit as st

        secret_url = st.secrets.get("DATABASE_URL")
        if secret_url:
            return str(secret_url).strip()
    except Exception:
        pass
    return None


def get_storage_backend() -> str:
    return "Neon PostgreSQL (Persistent)" if get_database_url() else "Local SQLite"


def _connect_pg(database_url: str):
    import psycopg

    return psycopg.connect(database_url, connect_timeout=10)


def _hash_password(password: str, salt_hex: str) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt_hex),
        PBKDF2_ITERATIONS,
    ).hex()


def init_auth_db() -> None:
    """Create users and audit_logs tables and seed the default demo analyst account."""
    database_url = get_database_url()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if database_url:
        with _connect_pg(database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS users (
                        id SERIAL PRIMARY KEY,
                        username TEXT UNIQUE NOT NULL,
                        full_name TEXT NOT NULL,
                        role TEXT NOT NULL,
                        password_hash TEXT NOT NULL,
                        salt TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS audit_logs (
                        id SERIAL PRIMARY KEY,
                        timestamp TEXT NOT NULL,
                        username TEXT NOT NULL,
                        analyst TEXT NOT NULL,
                        action TEXT NOT NULL,
                        details TEXT NOT NULL
                    )
                    """
                )
                cur.execute("SELECT 1 FROM users WHERE username = %s", ("analyst",))
                if not cur.fetchone():
                    salt = secrets.token_hex(16)
                    pw_hash = _hash_password("sentinel123", salt)
                    cur.execute(
                        """
                        INSERT INTO users (username, full_name, role, password_hash, salt, created_at)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        """,
                        ("analyst", "Demo SOC Analyst", "SOC Analyst", pw_hash, salt, now_str),
                    )
            conn.commit()
    else:
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    full_name TEXT NOT NULL,
                    role TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    salt TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    username TEXT NOT NULL,
                    analyst TEXT NOT NULL,
                    action TEXT NOT NULL,
                    details TEXT NOT NULL
                )
                """
            )
            existing = conn.execute(
                "SELECT 1 FROM users WHERE username = ?", ("analyst",)
            ).fetchone()
            if not existing:
                salt = secrets.token_hex(16)
                pw_hash = _hash_password("sentinel123", salt)
                conn.execute(
                    """
                    INSERT INTO users (username, full_name, role, password_hash, salt, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    ("analyst", "Demo SOC Analyst", "SOC Analyst", pw_hash, salt, now_str),
                )
            conn.commit()


def register_user(
    username: str, full_name: str, role: str, password: str
) -> tuple[bool, str]:
    """Register a new analyst account permanently."""
    clean_user = username.strip().lower()
    clean_name = full_name.strip()

    if len(clean_user) < 3 or " " in clean_user:
        return False, "Username must be at least 3 characters with no spaces."
    if not clean_name:
        return False, "Please enter your full name."
    if len(password) < 6:
        return False, "Password must be at least 6 characters long."

    salt = secrets.token_hex(16)
    pw_hash = _hash_password(password, salt)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    database_url = get_database_url()

    if database_url:
        import psycopg

        try:
            with _connect_pg(database_url) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO users (username, full_name, role, password_hash, salt, created_at)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        """,
                        (clean_user, clean_name, role, pw_hash, salt, now_str),
                    )
                conn.commit()
            return True, "Account created and saved to cloud database."
        except psycopg.errors.UniqueViolation:
            return False, f"Username '{clean_user}' is already taken."
        except Exception as e:
            return False, f"Database error: {e}"
    else:
        try:
            with sqlite3.connect(DB_PATH) as conn:
                conn.execute(
                    """
                    INSERT INTO users (username, full_name, role, password_hash, salt, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (clean_user, clean_name, role, pw_hash, salt, now_str),
                )
                conn.commit()
            return True, "Account created successfully."
        except sqlite3.IntegrityError:
            return False, f"Username '{clean_user}' is already taken."


def authenticate_user(username: str, password: str) -> dict | None:
    """Verify credentials using timing-safe hash comparison."""
    clean_user = username.strip().lower()
    database_url = get_database_url()

    if database_url:
        with _connect_pg(database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT username, full_name, role, password_hash, salt FROM users WHERE username = %s",
                    (clean_user,),
                )
                row = cur.fetchone()
    else:
        with sqlite3.connect(DB_PATH) as conn:
            row = conn.execute(
                "SELECT username, full_name, role, password_hash, salt FROM users WHERE username = ?",
                (clean_user,),
            ).fetchone()

    if not row:
        return None

    stored_user, full_name, role, stored_hash, salt = row
    if hmac.compare_digest(_hash_password(password, salt), stored_hash):
        return {
            "username": stored_user,
            "full_name": full_name,
            "role": role,
        }
    return None


def save_audit_event(
    timestamp: str, username: str, analyst: str, action: str, details: str
) -> None:
    """Persist an audit log entry to Neon PostgreSQL (or local SQLite)."""
    database_url = get_database_url()
    if database_url:
        with _connect_pg(database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO audit_logs (timestamp, username, analyst, action, details)
                    VALUES (%s, %s, %s, %s, %s)
                    """,
                    (timestamp, username, analyst, action, details),
                )
            conn.commit()
    else:
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute(
                """
                INSERT INTO audit_logs (timestamp, username, analyst, action, details)
                VALUES (?, ?, ?, ?, ?)
                """,
                (timestamp, username, analyst, action, details),
            )
            conn.commit()


def load_audit_events(username: str, limit: int = 200) -> list[dict]:
    """Load saved audit history for a returning user (newest first)."""
    database_url = get_database_url()
    if database_url:
        with _connect_pg(database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT timestamp, analyst, action, details
                    FROM audit_logs
                    WHERE username = %s
                    ORDER BY id DESC
                    LIMIT %s
                    """,
                    (username, limit),
                )
                rows = cur.fetchall()
    else:
        with sqlite3.connect(DB_PATH) as conn:
            rows = conn.execute(
                """
                SELECT timestamp, analyst, action, details
                FROM audit_logs
                WHERE username = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (username, limit),
            ).fetchall()

    return [
        {
            "Timestamp": r[0],
            "Analyst": r[1],
            "Action": r[2],
            "Details": r[3],
        }
        for r in rows
    ]