import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from werkzeug.security import check_password_hash, generate_password_hash

from config import Config

DB_PATH = Config.BASE_DIR / "database" / "app.db"


def get_connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db() -> None:
    with get_connection() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                name TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'employee',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                original_name TEXT NOT NULL,
                file_type TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                chunk_count INTEGER DEFAULT 0,
                uploaded_by INTEGER NOT NULL,
                uploaded_at TEXT NOT NULL,
                status TEXT DEFAULT 'indexed',
                FOREIGN KEY (uploaded_by) REFERENCES users(id)
            );

            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                sources TEXT,
                confidence REAL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id)
            );

            CREATE TABLE IF NOT EXISTS query_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                query TEXT NOT NULL,
                topic TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id)
            );

            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                message_id INTEGER NOT NULL,
                rating INTEGER NOT NULL,
                comment TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id),
                FOREIGN KEY (message_id) REFERENCES chat_messages(id)
            );
        """)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# --- Users ---

def seed_default_users() -> None:
    with get_connection() as conn:
        if conn.execute("SELECT 1 FROM users LIMIT 1").fetchone():
            return
        for email, name, role, password in (
            (Config.DEFAULT_ADMIN_EMAIL, "Admin User", "admin", Config.DEFAULT_ADMIN_PASSWORD),
            (Config.DEFAULT_EMPLOYEE_EMAIL, "Employee User", "employee", Config.DEFAULT_EMPLOYEE_PASSWORD),
        ):
            conn.execute(
                "INSERT INTO users (email, password_hash, name, role, created_at) VALUES (?, ?, ?, ?, ?)",
                (email, generate_password_hash(password), name, role, _now()),
            )


def get_user_by_id(user_id: int) -> dict | None:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return dict(row) if row else None


def get_user_by_email(email: str) -> dict | None:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM users WHERE email = ?", (email.lower(),)).fetchone()
        return dict(row) if row else None


def verify_user(email: str, password: str) -> dict | None:
    user = get_user_by_email(email)
    if user and check_password_hash(user["password_hash"], password):
        return user
    return None


def get_all_users() -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM users ORDER BY created_at DESC").fetchall()
        return [dict(r) for r in rows]


def create_user(name: str, email: str, password: str, role: str) -> None:
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO users (email, password_hash, name, role, created_at) VALUES (?, ?, ?, ?, ?)",
            (email.lower(), generate_password_hash(password), name, role, _now()),
        )


def delete_user(user_id: int) -> None:
    with get_connection() as conn:
        conn.execute("DELETE FROM users WHERE id = ?", (user_id,))


def count_users() -> int:
    with get_connection() as conn:
        return conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]


# --- Documents ---

def create_document(filename: str, original_name: str, file_type: str,
                    file_size: int, uploaded_by: int, status: str = "processing") -> int:
    with get_connection() as conn:
        cur = conn.execute(
            """INSERT INTO documents (filename, original_name, file_type, file_size,
               uploaded_by, uploaded_at, status) VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (filename, original_name, file_type, file_size, uploaded_by, _now(), status),
        )
        if cur.lastrowid is None:
            raise RuntimeError("Failed to create document")
        return cur.lastrowid


def update_document(doc_id: int, chunk_count: int | None = None, status: str | None = None) -> None:
    with get_connection() as conn:
        if chunk_count is not None and status is not None:
            conn.execute(
                "UPDATE documents SET chunk_count = ?, status = ? WHERE id = ?",
                (chunk_count, status, doc_id),
            )
        elif status is not None:
            conn.execute("UPDATE documents SET status = ? WHERE id = ?", (status, doc_id))


def get_document(doc_id: int) -> dict | None:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        return dict(row) if row else None


def get_all_documents() -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM documents ORDER BY uploaded_at DESC").fetchall()
        return [dict(r) for r in rows]


def get_indexed_documents() -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM documents WHERE status = 'indexed' ORDER BY uploaded_at DESC"
        ).fetchall()
        return [dict(r) for r in rows]


def delete_document(doc_id: int) -> dict | None:
    doc = get_document(doc_id)
    if doc:
        with get_connection() as conn:
            conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
    return doc


def count_documents() -> int:
    with get_connection() as conn:
        return conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]


# --- Chat ---

def save_chat_message(user_id: int, session_id: str, role: str, content: str,
                      sources: str | None = None, confidence: float | None = None) -> int:
    with get_connection() as conn:
        cur = conn.execute(
            """INSERT INTO chat_messages (user_id, session_id, role, content, sources, confidence, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (user_id, session_id, role, content, sources, confidence, _now()),
        )
        if cur.lastrowid is None:
            raise RuntimeError("Failed to retrieve inserted chat message ID")
        return cur.lastrowid


def get_chat_history(user_id: int, session_id: str) -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT * FROM chat_messages WHERE user_id = ? AND session_id = ?
               ORDER BY created_at ASC""",
            (user_id, session_id),
        ).fetchall()
        return [dict(r) for r in rows]


# --- Query logs ---

def log_query(user_id: int, query: str, topic: str) -> None:
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO query_logs (user_id, query, topic, created_at) VALUES (?, ?, ?, ?)",
            (user_id, query, topic, _now()),
        )


def count_queries() -> int:
    with get_connection() as conn:
        return conn.execute("SELECT COUNT(*) FROM query_logs").fetchone()[0]


def get_top_topics(limit: int = 10) -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT topic, COUNT(*) as count FROM query_logs
               GROUP BY topic ORDER BY count DESC LIMIT ?""",
            (limit,),
        ).fetchall()
        return [{"topic": r["topic"] or "General", "count": r["count"]} for r in rows]


def get_daily_stats(days: int = 7) -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT date(created_at) as day, COUNT(*) as count
               FROM query_logs
               WHERE created_at >= datetime('now', ?)
               GROUP BY day ORDER BY day""",
            (f"-{days} days",),
        ).fetchall()
        return [{"date": r["day"], "count": r["count"]} for r in rows]


# --- Feedback ---

def save_feedback(user_id: int, message_id: int, rating: int, comment: str = "") -> None:
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO feedback (user_id, message_id, rating, comment, created_at) VALUES (?, ?, ?, ?, ?)",
            (user_id, message_id, rating, comment, _now()),
        )


def count_feedback(positive_only: bool = False) -> int:
    with get_connection() as conn:
        if positive_only:
            return conn.execute("SELECT COUNT(*) FROM feedback WHERE rating > 0").fetchone()[0]
        return conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
