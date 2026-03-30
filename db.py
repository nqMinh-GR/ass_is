"""
db.py — SQLite helpers for the Football Detection Streamlit app.
"""

import sqlite3
import hashlib
import os

DB_PATH = os.environ.get("FOOTBALL_DB_PATH", "/content/football_app.db")


def _connect():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create tables and seed default accounts if the DB is new."""
    conn = _connect()
    c = conn.cursor()

    c.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            username      TEXT    UNIQUE NOT NULL,
            password_hash TEXT    NOT NULL,
            role          TEXT    NOT NULL DEFAULT 'user',
            is_active     INTEGER NOT NULL DEFAULT 1,
            max_mb        REAL    NOT NULL DEFAULT 500.0,
            created_at    TEXT    NOT NULL DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS login_logs (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id    INTEGER NOT NULL REFERENCES users(id),
            logged_at  TEXT    NOT NULL DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS upload_logs (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id     INTEGER NOT NULL REFERENCES users(id),
            filename    TEXT    NOT NULL,
            size_mb     REAL    NOT NULL,
            uploaded_at TEXT    NOT NULL DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS hyperparams (
            key   TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS training_uploads (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id     INTEGER NOT NULL REFERENCES users(id),
            filename    TEXT    NOT NULL,
            size_mb     REAL    NOT NULL,
            note        TEXT,
            uploaded_at TEXT    NOT NULL DEFAULT (datetime('now'))
        );
    """)

    # Seed default accounts
    defaults = [
        ("admin",         "admin123", "admin"),
        ("datascientist", "ds123",    "datascientist"),
        ("user1",         "user123",  "user"),
    ]
    for uname, pwd, role in defaults:
        c.execute(
            "INSERT OR IGNORE INTO users (username, password_hash, role) VALUES (?,?,?)",
            (uname, _hash(pwd), role)
        )

    # Seed default hyperparams
    default_params = {
        "CONF_THRESHOLD":       "0.5",
        "RANSAC_THRESHOLD":     "5.0",
        "POSSESSION_THRESHOLD": "250.0",
        "HOMOGRAPHY_HISTORY":   "5",
        "STRIDE":               "30",
        "CONF_DETECT":          "0.3",
        "NMS_THRESHOLD":        "0.5",
        "BALL_PAD_PX":          "10",
    }
    for k, v in default_params.items():
        c.execute("INSERT OR IGNORE INTO hyperparams (key, value) VALUES (?,?)", (k, v))

    conn.commit()
    conn.close()


# ── Auth ──────────────────────────────────────────────────────────────────────

def _hash(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()


def authenticate(username: str, password: str):
    """Return user Row if credentials valid and active, else None."""
    conn = _connect()
    user = conn.execute(
        "SELECT * FROM users WHERE username=? AND password_hash=? AND is_active=1",
        (username, _hash(password))
    ).fetchone()
    if user:
        conn.execute("INSERT INTO login_logs (user_id) VALUES (?)", (user["id"],))
        conn.commit()
    conn.close()
    return user


# ── Admin ─────────────────────────────────────────────────────────────────────

def get_all_users():
    conn = _connect()
    rows = conn.execute("""
        SELECT
            u.id, u.username, u.role, u.is_active, u.max_mb, u.created_at,
            COUNT(DISTINCT ll.id) AS login_count,
            COUNT(DISTINCT ul.id) AS upload_count
        FROM users u
        LEFT JOIN login_logs  ll ON ll.user_id = u.id
        LEFT JOIN upload_logs ul ON ul.user_id = u.id
        GROUP BY u.id ORDER BY u.id
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def create_user(username: str, password: str, role: str, max_mb: float = 500.0):
    conn = _connect()
    try:
        conn.execute(
            "INSERT INTO users (username, password_hash, role, max_mb) VALUES (?,?,?,?)",
            (username, _hash(password), role, max_mb)
        )
        conn.commit()
        return True, "Account created."
    except sqlite3.IntegrityError:
        return False, "Username already exists."
    finally:
        conn.close()


def update_user(user_id: int, is_active: int = None, max_mb: float = None):
    conn = _connect()
    if is_active is not None:
        conn.execute("UPDATE users SET is_active=? WHERE id=?", (is_active, user_id))
    if max_mb is not None:
        conn.execute("UPDATE users SET max_mb=? WHERE id=?", (max_mb, user_id))
    conn.commit()
    conn.close()


def get_upload_logs(user_id: int = None):
    conn = _connect()
    if user_id:
        rows = conn.execute(
            "SELECT * FROM upload_logs WHERE user_id=? ORDER BY uploaded_at DESC",
            (user_id,)
        ).fetchall()
    else:
        rows = conn.execute(
            """SELECT ul.*, u.username
               FROM upload_logs ul
               JOIN users u ON u.id = ul.user_id
               ORDER BY ul.uploaded_at DESC"""
        ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_user_max_mb(user_id: int) -> float:
    conn = _connect()
    row = conn.execute("SELECT max_mb FROM users WHERE id=?", (user_id,)).fetchone()
    conn.close()
    return row["max_mb"] if row else 500.0


def log_upload(user_id: int, filename: str, size_mb: float):
    conn = _connect()
    conn.execute(
        "INSERT INTO upload_logs (user_id, filename, size_mb) VALUES (?,?,?)",
        (user_id, filename, size_mb)
    )
    conn.commit()
    conn.close()


# ── Hyperparams ───────────────────────────────────────────────────────────────

def get_hyperparams() -> dict:
    conn = _connect()
    rows = conn.execute("SELECT key, value FROM hyperparams").fetchall()
    conn.close()
    return {r["key"]: r["value"] for r in rows}


def set_hyperparam(key: str, value):
    conn = _connect()
    conn.execute(
        "INSERT OR REPLACE INTO hyperparams (key, value) VALUES (?,?)",
        (key, str(value))
    )
    conn.commit()
    conn.close()


# ── Training uploads ──────────────────────────────────────────────────────────

def log_training_upload(user_id: int, filename: str, size_mb: float, note: str = ""):
    conn = _connect()
    conn.execute(
        "INSERT INTO training_uploads (user_id, filename, size_mb, note) VALUES (?,?,?,?)",
        (user_id, filename, size_mb, note or "")
    )
    conn.commit()
    conn.close()


def get_training_uploads():
    conn = _connect()
    rows = conn.execute("""
        SELECT tu.*, u.username
        FROM training_uploads tu
        JOIN users u ON u.id = tu.user_id
        ORDER BY tu.uploaded_at DESC
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]
