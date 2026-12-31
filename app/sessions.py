from datetime import datetime, timezone
import json
import sqlite3
import threading
import uuid
from typing import Callable

from app.config import (
    SESSIONS_DB_PATH,
    SESSION_RECENT_MESSAGES,
    SESSION_SUMMARY_THRESHOLD,
)

_db_lock = threading.Lock()
DEFAULT_TITLE = "New Chat"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _connect() -> sqlite3.Connection:
    SESSIONS_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(SESSIONS_DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def init_db() -> None:
    with _db_lock, _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                rolling_summary TEXT NOT NULL DEFAULT '',
                summarized_until_id INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_messages_session_id
            ON messages(session_id, id);
            """
        )


def _auto_title(question: str) -> str:
    compact = " ".join((question or "").split()).strip()
    if not compact:
        return DEFAULT_TITLE
    if len(compact) <= 56:
        return compact
    return compact[:53].rstrip() + "..."


def create_session(title: str | None = None) -> dict:
    init_db()
    session_id = uuid.uuid4().hex
    clean_title = (title or "").strip() or DEFAULT_TITLE
    now = _utc_now()
    with _db_lock, _connect() as conn:
        conn.execute(
            """
            INSERT INTO sessions (id, title, rolling_summary, summarized_until_id, created_at, updated_at)
            VALUES (?, ?, '', 0, ?, ?)
            """,
            (session_id, clean_title, now, now),
        )
    return {
        "id": session_id,
        "title": clean_title,
        "rolling_summary": "",
        "message_count": 0,
        "created_at": now,
        "updated_at": now,
    }


def list_sessions(limit: int = 50) -> list[dict]:
    init_db()
    with _db_lock, _connect() as conn:
        rows = conn.execute(
            """
            SELECT s.id, s.title, s.rolling_summary, s.created_at, s.updated_at,
                   COUNT(m.id) AS message_count
            FROM sessions s
            LEFT JOIN messages m ON m.session_id = s.id
            GROUP BY s.id
            ORDER BY s.updated_at DESC
            LIMIT ?
            """,
            (max(1, limit),),
        ).fetchall()
    return [
        {
            "id": row["id"],
            "title": row["title"],
            "has_summary": bool(row["rolling_summary"]),
            "message_count": int(row["message_count"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
        for row in rows
    ]


def _parse_message_row(row: sqlite3.Row) -> dict:
    try:
        metadata = json.loads(row["metadata_json"] or "{}")
    except json.JSONDecodeError:
        metadata = {}
    return {
        "id": int(row["id"]),
        "role": row["role"],
        "content": row["content"],
        "metadata": metadata,
        "created_at": row["created_at"],
    }


def get_session(session_id: str) -> dict | None:
    init_db()
    with _db_lock, _connect() as conn:
        row = conn.execute(
            """
            SELECT id, title, rolling_summary, summarized_until_id, created_at, updated_at
            FROM sessions
            WHERE id = ?
            """,
            (session_id,),
        ).fetchone()
        if not row:
            return None
        msg_rows = conn.execute(
            """
            SELECT id, role, content, metadata_json, created_at
            FROM messages
            WHERE session_id = ?
            ORDER BY id ASC
            """,
            (session_id,),
        ).fetchall()
    messages = [_parse_message_row(m) for m in msg_rows]
    return {
        "id": row["id"],
        "title": row["title"],
        "rolling_summary": row["rolling_summary"],
        "summarized_until_id": int(row["summarized_until_id"]),
        "message_count": len(messages),
        "messages": messages,
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def get_session_messages(session_id: str) -> list[dict] | None:
    session = get_session(session_id)
    if session is None:
        return None
    return session["messages"]


def rename_session(session_id: str, title: str) -> dict | None:
    init_db()
    clean_title = title.strip()
    if not clean_title:
        raise ValueError("Session title cannot be empty.")
    now = _utc_now()
    with _db_lock, _connect() as conn:
        cur = conn.execute(
            "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?",
            (clean_title, now, session_id),
        )
        if cur.rowcount == 0:
            return None
    return get_session(session_id)


def delete_session(session_id: str) -> bool:
    init_db()
    with _db_lock, _connect() as conn:
        cur = conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        return cur.rowcount > 0


def append_message(
    session_id: str,
    role: str,
    content: str,
    metadata: dict | None = None,
) -> dict:
    init_db()
    now = _utc_now()
    metadata_json = json.dumps(metadata or {}, ensure_ascii=False)
    with _db_lock, _connect() as conn:
        row = conn.execute(
            "SELECT id, title FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        if not row:
            raise KeyError(f"Session not found: {session_id}")

        cur = conn.execute(
            """
            INSERT INTO messages (session_id, role, content, metadata_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (session_id, role, content, metadata_json, now),
        )
        msg_id = int(cur.lastrowid)

        new_title = row["title"]
        if role == "user" and row["title"] == DEFAULT_TITLE:
            new_title = _auto_title(content)

        conn.execute(
            "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?",
            (new_title, now, session_id),
        )
    return {
        "id": msg_id,
        "role": role,
        "content": content,
        "metadata": metadata or {},
        "created_at": now,
    }


def build_agent_context(session_id: str) -> tuple[str, list[dict]]:
    """Return `(rolling_summary, recent_history)` for a stored session."""
    init_db()
    with _db_lock, _connect() as conn:
        row = conn.execute(
            "SELECT rolling_summary, summarized_until_id FROM sessions WHERE id = ?",
            (session_id,),
        ).fetchone()
        if not row:
            raise KeyError(f"Session not found: {session_id}")
        summarized_until_id = int(row["summarized_until_id"])
        rolling_summary = row["rolling_summary"] or ""
        msg_rows = conn.execute(
            """
            SELECT role, content
            FROM messages
            WHERE session_id = ? AND id > ?
            ORDER BY id ASC
            """,
            (session_id, summarized_until_id),
        ).fetchall()

    recent = [{"role": r["role"], "content": r["content"]} for r in msg_rows]
    return rolling_summary, recent[-max(2, SESSION_RECENT_MESSAGES) :]


def maybe_summarize_session(
    session_id: str,
    summarizer_fn: Callable[[str, list[dict]], str],
    threshold: int = SESSION_SUMMARY_THRESHOLD,
    keep_recent: int = SESSION_RECENT_MESSAGES,
) -> bool:
    """Compact older unsummarized turns into `rolling_summary` when threshold is met."""
    init_db()
    with _db_lock, _connect() as conn:
        row = conn.execute(
            "SELECT rolling_summary, summarized_until_id FROM sessions WHERE id = ?",
            (session_id,),
        ).fetchone()
        if not row:
            return False
        existing_summary = row["rolling_summary"] or ""
        summarized_until_id = int(row["summarized_until_id"])
        unsummarized = conn.execute(
            """
            SELECT id, role, content
            FROM messages
            WHERE session_id = ? AND id > ?
            ORDER BY id ASC
            """,
            (session_id, summarized_until_id),
        ).fetchall()

    if len(unsummarized) < max(threshold, keep_recent + 2):
        return False

    to_summarize = unsummarized[: len(unsummarized) - keep_recent]
    if not to_summarize:
        return False

    older_turns = [{"role": r["role"], "content": r["content"]} for r in to_summarize]
    new_cutoff_id = int(to_summarize[-1]["id"])

    try:
        updated_summary = (summarizer_fn(existing_summary, older_turns) or "").strip()
    except Exception:
        return False

    if not updated_summary:
        return False

    with _db_lock, _connect() as conn:
        conn.execute(
            """
            UPDATE sessions
            SET rolling_summary = ?, summarized_until_id = ?, updated_at = ?
            WHERE id = ? AND summarized_until_id < ?
            """,
            (updated_summary, new_cutoff_id, _utc_now(), session_id, new_cutoff_id),
        )
    return True


init_db()
