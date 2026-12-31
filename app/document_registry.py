from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading

from app.config import DOCUMENTS_DB_PATH

_reg_lock = threading.Lock()
DEFAULT_WORKSPACE = "default"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _connect() -> sqlite3.Connection:
    DOCUMENTS_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DOCUMENTS_DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def init_registry() -> None:
    with _reg_lock, _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                stored_filename TEXT NOT NULL UNIQUE,
                file_hash TEXT NOT NULL UNIQUE,
                extension TEXT NOT NULL,
                size_bytes INTEGER NOT NULL DEFAULT 0,
                workspace TEXT NOT NULL DEFAULT 'default',
                tags_json TEXT NOT NULL DEFAULT '[]',
                page_count INTEGER NOT NULL DEFAULT 0,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                ocr_pages INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'queued',
                progress_message TEXT NOT NULL DEFAULT '',
                error_message TEXT NOT NULL DEFAULT '',
                uploaded_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_documents_workspace
            ON documents(workspace);

            CREATE INDEX IF NOT EXISTS idx_documents_status
            ON documents(status);
            """
        )


def normalize_workspace(workspace: str | None) -> str:
    cleaned = " ".join((workspace or "").strip().split()).lower()
    return cleaned or DEFAULT_WORKSPACE


def normalize_tags(tags: list[str] | str | None) -> list[str]:
    if tags is None:
        return []
    if isinstance(tags, str):
        raw_items = tags.split(",")
    else:
        raw_items = tags
    seen: set[str] = set()
    result: list[str] = []
    for item in raw_items:
        tag = " ".join(str(item).strip().split()).lower()
        if tag and tag not in seen:
            seen.add(tag)
            result.append(tag)
    return result


def _row_to_dict(row: sqlite3.Row) -> dict:
    try:
        tags = json.loads(row["tags_json"] or "[]")
    except json.JSONDecodeError:
        tags = []
    return {
        "doc_id": row["doc_id"],
        "filename": row["filename"],
        "stored_filename": row["stored_filename"],
        "file_hash": row["file_hash"],
        "extension": row["extension"],
        "size_bytes": int(row["size_bytes"]),
        "workspace": row["workspace"],
        "tags": tags,
        "page_count": int(row["page_count"]),
        "pages": int(row["page_count"]),
        "chunks": int(row["chunk_count"]),
        "chunk_count": int(row["chunk_count"]),
        "ocr_pages": int(row["ocr_pages"]),
        "status": row["status"],
        "progress_message": row["progress_message"],
        "error_message": row["error_message"],
        "uploaded_at": row["uploaded_at"],
        "updated_at": row["updated_at"],
    }


def register_document(
    *,
    doc_id: str,
    filename: str,
    stored_filename: str,
    file_hash: str,
    extension: str,
    size_bytes: int,
    workspace: str | None = None,
    tags: list[str] | str | None = None,
    status: str = "queued",
    progress_message: str = "Queued for indexing",
    page_count: int = 0,
    chunk_count: int = 0,
    ocr_pages: int = 0,
) -> dict:
    init_registry()
    ws = normalize_workspace(workspace)
    norm_tags = normalize_tags(tags)
    now = _utc_now()
    with _reg_lock, _connect() as conn:
        # Handle hypothetical 12-char prefix collision by extending doc_id length
        candidate_id = doc_id
        existing_same_id = conn.execute(
            "SELECT file_hash FROM documents WHERE doc_id = ?", (candidate_id,)
        ).fetchone()
        if existing_same_id and existing_same_id["file_hash"] != file_hash:
            candidate_id = file_hash[:16]

        conn.execute(
            """
            INSERT INTO documents (
                doc_id, filename, stored_filename, file_hash, extension,
                size_bytes, workspace, tags_json, page_count, chunk_count,
                ocr_pages, status, progress_message, error_message,
                uploaded_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', ?, ?)
            """,
            (
                candidate_id,
                filename,
                stored_filename,
                file_hash,
                extension.lower(),
                int(size_bytes),
                ws,
                json.dumps(norm_tags, ensure_ascii=False),
                int(page_count),
                int(chunk_count),
                int(ocr_pages),
                status,
                progress_message,
                now,
                now,
            ),
        )
        row = conn.execute(
            "SELECT * FROM documents WHERE doc_id = ?", (candidate_id,)
        ).fetchone()
    return _row_to_dict(row)


def get_by_hash(file_hash: str) -> dict | None:
    init_registry()
    with _reg_lock, _connect() as conn:
        row = conn.execute(
            "SELECT * FROM documents WHERE file_hash = ?", (file_hash,)
        ).fetchone()
    return _row_to_dict(row) if row else None


def get_document(identifier: str) -> dict | None:
    """Resolve a document by doc_id, stored_filename, or unique original filename."""
    init_registry()
    clean = (identifier or "").strip()
    if not clean:
        return None
    base = Path(clean).name
    with _reg_lock, _connect() as conn:
        row = conn.execute(
            "SELECT * FROM documents WHERE doc_id = ? OR stored_filename = ?",
            (clean, base),
        ).fetchone()
        if row:
            return _row_to_dict(row)
        rows = conn.execute(
            "SELECT * FROM documents WHERE lower(filename) = lower(?)",
            (base,),
        ).fetchall()
        if len(rows) == 1:
            return _row_to_dict(rows[0])
    return None


def update_status(
    doc_id: str,
    status: str,
    *,
    page_count: int | None = None,
    chunk_count: int | None = None,
    ocr_pages: int | None = None,
    progress_message: str | None = None,
    error_message: str | None = None,
) -> dict | None:
    init_registry()
    fields = ["status = ?", "updated_at = ?"]
    params: list = [status, _utc_now()]
    if page_count is not None:
        fields.append("page_count = ?")
        params.append(int(page_count))
    if chunk_count is not None:
        fields.append("chunk_count = ?")
        params.append(int(chunk_count))
    if ocr_pages is not None:
        fields.append("ocr_pages = ?")
        params.append(int(ocr_pages))
    if progress_message is not None:
        fields.append("progress_message = ?")
        params.append(progress_message)
    if error_message is not None:
        fields.append("error_message = ?")
        params.append(error_message)
    params.append(doc_id)

    with _reg_lock, _connect() as conn:
        cur = conn.execute(
            f"UPDATE documents SET {', '.join(fields)} WHERE doc_id = ?",
            params,
        )
        if cur.rowcount == 0:
            return None
        row = conn.execute(
            "SELECT * FROM documents WHERE doc_id = ?", (doc_id,)
        ).fetchone()
    return _row_to_dict(row) if row else None


def update_metadata(
    identifier: str,
    *,
    workspace: str | None = None,
    tags: list[str] | str | None = None,
) -> dict | None:
    doc = get_document(identifier)
    if not doc:
        return None
    fields = ["updated_at = ?"]
    params: list = [_utc_now()]
    if workspace is not None:
        fields.append("workspace = ?")
        params.append(normalize_workspace(workspace))
    if tags is not None:
        fields.append("tags_json = ?")
        params.append(json.dumps(normalize_tags(tags), ensure_ascii=False))
    params.append(doc["doc_id"])

    with _reg_lock, _connect() as conn:
        conn.execute(
            f"UPDATE documents SET {', '.join(fields)} WHERE doc_id = ?",
            params,
        )
        row = conn.execute(
            "SELECT * FROM documents WHERE doc_id = ?", (doc["doc_id"],)
        ).fetchone()
    return _row_to_dict(row) if row else None


def list_documents(
    workspace: str | None = None,
    tags: list[str] | str | None = None,
    status: str | None = None,
) -> list[dict]:
    init_registry()
    clauses: list[str] = []
    params: list = []
    if workspace and workspace.strip():
        clauses.append("workspace = ?")
        params.append(normalize_workspace(workspace))
    if status and status.strip():
        clauses.append("status = ?")
        params.append(status.strip().lower())

    sql = "SELECT * FROM documents"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY uploaded_at DESC"

    with _reg_lock, _connect() as conn:
        rows = conn.execute(sql, params).fetchall()

    docs = [_row_to_dict(r) for r in rows]
    req_tags = set(normalize_tags(tags))
    if req_tags:
        docs = [d for d in docs if req_tags.issubset(set(d["tags"]))]
    return docs


def matching_stored_filenames(
    workspace: str | None = None,
    tags: list[str] | str | None = None,
) -> list[str] | None:
    """Return allowed stored filenames for workspace/tag scope, or None if unfiltered."""
    has_ws = bool(workspace and workspace.strip())
    norm_tags = normalize_tags(tags)
    if not has_ws and not norm_tags:
        return None
    docs = list_documents(
        workspace=workspace if has_ws else None,
        tags=norm_tags if norm_tags else None,
        status="indexed",
    )
    return [d["stored_filename"] for d in docs]


def list_workspaces_and_tags() -> dict:
    docs = list_documents()
    ws_counts: dict[str, int] = {}
    tag_counts: dict[str, int] = {}
    for doc in docs:
        ws = doc["workspace"]
        ws_counts[ws] = ws_counts.get(ws, 0) + 1
        for tag in doc["tags"]:
            tag_counts[tag] = tag_counts.get(tag, 0) + 1
    return {
        "workspaces": [
            {"name": name, "count": count}
            for name, count in sorted(ws_counts.items())
        ],
        "tags": [
            {"name": name, "count": count}
            for name, count in sorted(tag_counts.items())
        ],
    }


def delete_record(identifier: str) -> dict | None:
    doc = get_document(identifier)
    if not doc:
        return None
    with _reg_lock, _connect() as conn:
        conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc["doc_id"],))
    return doc


def sync_from_chroma_docs(chroma_docs: list[dict], documents_path: Path) -> int:
    """Backfill pre-existing ChromaDB documents into the SQLite registry if missing."""
    init_registry()
    inserted = 0
    for item in chroma_docs:
        stored_name = item.get("filename", "")
        if not stored_name:
            continue
        if get_document(stored_name) is not None:
            continue
        file_path = documents_path / Path(stored_name).name
        size_bytes = file_path.stat().st_size if file_path.exists() else 0
        file_hash = item.get("file_hash") or f"legacy-{item.get('doc_id') or stored_name}"
        doc_id = item.get("doc_id") or file_hash[:12]
        display_name = item.get("display_name") or stored_name
        ext = Path(stored_name).suffix.lower() or ".bin"
        try:
            register_document(
                doc_id=doc_id,
                filename=display_name,
                stored_filename=stored_name,
                file_hash=file_hash,
                extension=ext,
                size_bytes=size_bytes,
                workspace=DEFAULT_WORKSPACE,
                tags=[],
                status="indexed",
                progress_message="Indexed",
                page_count=int(item.get("pages", 1)),
                chunk_count=int(item.get("chunks", 0)),
            )
            inserted += 1
        except sqlite3.IntegrityError:
            continue
    return inserted


init_registry()
