import hashlib
import json
import mimetypes
from pathlib import Path
from typing import Literal
import uuid
import requests

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import (
    DOCUMENTS_PATH,
    MAX_READ_PAGES,
    MAX_UPLOAD_MB,
    OLLAMA_BASE_URL,
    OLLAMA_CHAT_MODEL,
    OLLAMA_EMBED_MODEL,
)
from app.document_loader import SUPPORTED_EXTENSIONS
from app.document_registry import (
    delete_record,
    get_by_hash,
    get_document as get_registry_document,
    list_documents as list_registry_documents,
    list_workspaces_and_tags,
    matching_stored_filenames,
    normalize_tags,
    register_document,
    sync_from_chroma_docs,
    update_metadata,
)
from app.indexing_queue import indexing_queue
from app.vector_store import (
    delete_document,
    get_document_outline,
    list_indexed_documents,
    read_document_pages,
    resolve_source_name,
    search,
)
from app.agent import (
    answer_question,
    answer_question_stream,
    summarize_conversation,
)
from app.ollama_client import OllamaError
from app.sessions import (
    append_message,
    build_agent_context,
    create_session,
    delete_session,
    get_session,
    get_session_messages,
    list_sessions,
    maybe_summarize_session,
    rename_session,
)
from app.workflows import (
    compare_documents,
    extract_structured_data,
    summarize_document,
)

UPLOAD_CHUNK_BYTES = 1024 * 1024
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Local Document Intelligence Agent",
    version="2.1.0",
    description="Agentic RAG API powered by Ollama and ChromaDB with Hybrid Search, OCR, Async Queue, Workspaces/Tags, Persistent Sessions, Workflows, and Citation Viewer UI.",
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _sync_registry() -> None:
    try:
        sync_from_chroma_docs(list_indexed_documents(), DOCUMENTS_PATH)
    except Exception:
        pass


# --- Request Schemas ---

class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=5000)
    history: list[dict] = Field(default_factory=list)
    session_id: str | None = None
    source: str | None = None
    workspace: str | None = None
    tags: list[str] = Field(default_factory=list)


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=2000)
    top_k: int = Field(default=8, ge=1, le=30)
    source: str | None = None
    workspace: str | None = None
    tags: list[str] = Field(default_factory=list)
    mode: Literal["hybrid", "vector", "keyword"] = "hybrid"


class UpdateDocumentRequest(BaseModel):
    workspace: str | None = Field(default=None, max_length=80)
    tags: list[str] | None = Field(default=None, max_length=20)


class CreateSessionRequest(BaseModel):
    title: str | None = Field(default=None, max_length=120)


class RenameSessionRequest(BaseModel):
    title: str = Field(min_length=1, max_length=120)


class SummarizeWorkflowRequest(BaseModel):
    source: str = Field(min_length=1, max_length=500)
    focus: str | None = Field(default=None, max_length=500)
    max_pages: int = Field(default=10, ge=1, le=20)


class CompareWorkflowRequest(BaseModel):
    sources: list[str] = Field(min_length=2, max_length=4)
    topic: str | None = Field(default=None, max_length=500)
    criteria: list[str] = Field(default_factory=list, max_length=8)


class ExtractWorkflowRequest(BaseModel):
    source: str = Field(min_length=1, max_length=500)
    instruction: str = Field(min_length=3, max_length=1000)
    columns: list[str] = Field(default_factory=list, max_length=12)
    start_page: int | None = Field(default=None, ge=1)
    end_page: int | None = Field(default=None, ge=1)


# --- Frontend Entrypoint ---

@app.get("/", include_in_schema=False)
def serve_ui():
    index_file_path = STATIC_DIR / "index.html"
    if not index_file_path.exists():
        raise HTTPException(status_code=404, detail="Web UI not found.")
    return FileResponse(index_file_path)


# --- Health ---

@app.get("/health")
def health():
    models_available: list[str] = []
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=10)
        response.raise_for_status()
        ollama_status = "connected"
        models_available = [
            m.get("name", "") for m in response.json().get("models", [])
        ]
    except Exception:
        ollama_status = "unavailable"

    def _has_model(target: str) -> bool:
        return any(
            name == target or name.startswith(f"{target}:")
            for name in models_available
        )

    return {
        "status": "ok",
        "ollama": ollama_status,
        "models": {
            "chat": OLLAMA_CHAT_MODEL,
            "chat_available": _has_model(OLLAMA_CHAT_MODEL),
            "embed": OLLAMA_EMBED_MODEL,
            "embed_available": _has_model(OLLAMA_EMBED_MODEL),
        },
        "indexed_documents": len(list_indexed_documents()),
        "queued_jobs": indexing_queue.pending_count(),
    }


# --- Documents & Background Indexing Queue ---

@app.post("/documents/upload", status_code=202)
async def upload_document(
    file: UploadFile = File(...),
    workspace: str = Form("default"),
    tags: str = Form(""),
    wait: bool = Query(default=False, description="Set true to wait synchronously for indexing to complete."),
):
    _sync_registry()
    filename = Path(file.filename or "").name
    if not filename or filename in {".", ".."}:
        raise HTTPException(status_code=400, detail="A valid filename is required.")
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported extension. Allowed: {sorted(SUPPORTED_EXTENSIONS)}",
        )

    max_bytes = MAX_UPLOAD_MB * 1024 * 1024
    safe_name = f"{uuid.uuid4().hex}_{filename}"
    destination = DOCUMENTS_PATH / safe_name
    total_written = 0
    hasher = hashlib.sha256()

    try:
        with destination.open("wb") as out:
            while chunk := await file.read(UPLOAD_CHUNK_BYTES):
                total_written += len(chunk)
                if total_written > max_bytes:
                    raise HTTPException(
                        status_code=413, detail="File exceeds upload size limit."
                    )
                hasher.update(chunk)
                out.write(chunk)
    except HTTPException:
        destination.unlink(missing_ok=True)
        raise
    except Exception as exc:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        await file.close()

    file_hash = hasher.hexdigest()
    existing = get_by_hash(file_hash)
    if existing:
        if existing["status"] in {"indexed", "queued", "indexing"}:
            destination.unlink(missing_ok=True)
            # Optionally merge newly provided tags or workspace if user specified them
            if tags.strip():
                merged_tags = normalize_tags([*existing["tags"], *normalize_tags(tags)])
                existing = update_metadata(existing["doc_id"], tags=merged_tags) or existing
            return JSONResponse(
                status_code=200,
                content={
                    **existing,
                    "status": "already_indexed" if existing["status"] == "indexed" else existing["status"],
                    "status_url": f"/documents/{existing['doc_id']}/status",
                },
            )
        # Previous failed/empty upload: remove stale record so user can retry cleanly
        delete_record(existing["doc_id"])

    record = register_document(
        doc_id=file_hash[:12],
        filename=filename,
        stored_filename=safe_name,
        file_hash=file_hash,
        extension=extension,
        size_bytes=total_written,
        workspace=workspace,
        tags=tags,
        status="queued",
        progress_message="Queued for background indexing",
    )

    done_event = indexing_queue.enqueue(record["doc_id"], destination)

    if wait:
        done_event.wait(timeout=300)
        final_doc = get_registry_document(record["doc_id"]) or record
        if final_doc["status"] == "failed":
            raise HTTPException(status_code=503, detail=final_doc.get("error_message") or "Indexing failed.")
        return JSONResponse(
            status_code=200,
            content={
                **final_doc,
                "status_url": f"/documents/{final_doc['doc_id']}/status",
            },
        )

    return JSONResponse(
        status_code=202,
        content={
            **record,
            "status_url": f"/documents/{record['doc_id']}/status",
        },
    )


@app.get("/documents")
def documents(
    workspace: str | None = Query(default=None),
    tag: str | None = Query(default=None),
    status: str | None = Query(default=None),
):
    _sync_registry()
    docs = list_registry_documents(
        workspace=workspace,
        tags=[tag] if tag else None,
        status=status,
    )
    enriched = []
    for doc in docs:
        path = DOCUMENTS_PATH / Path(doc["stored_filename"]).name
        enriched.append({
            **doc,
            "has_file": path.exists(),
            "status_url": f"/documents/{doc['doc_id']}/status",
        })
    return {"documents": enriched}


@app.get("/workspaces")
def workspaces():
    _sync_registry()
    return list_workspaces_and_tags()


@app.get("/documents/{doc_id}/status")
def get_document_status(doc_id: str):
    _sync_registry()
    doc = get_registry_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {
        "doc_id": doc["doc_id"],
        "filename": doc["filename"],
        "stored_filename": doc["stored_filename"],
        "status": doc["status"],
        "progress_message": doc["progress_message"],
        "error_message": doc["error_message"],
        "page_count": doc["page_count"],
        "chunks": doc["chunks"],
        "ocr_pages": doc["ocr_pages"],
        "workspace": doc["workspace"],
        "tags": doc["tags"],
        "uploaded_at": doc["uploaded_at"],
        "updated_at": doc["updated_at"],
    }


@app.patch("/documents/{doc_id}")
def patch_document_metadata(doc_id: str, request: UpdateDocumentRequest):
    _sync_registry()
    updated = update_metadata(
        doc_id,
        workspace=request.workspace,
        tags=request.tags,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Document not found.")
    return updated


@app.get("/documents/{doc_id}/outline")
def get_document_outline_endpoint(doc_id: str):
    _sync_registry()
    try:
        return get_document_outline(source=doc_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/documents/{doc_id}/pages")
def get_document_pages(
    doc_id: str,
    start_page: int = Query(default=1, ge=1),
    end_page: int | None = Query(default=None, ge=1),
):
    _sync_registry()
    try:
        return read_document_pages(
            source=doc_id,
            start_page=start_page,
            end_page=end_page,
            max_pages=MAX_READ_PAGES,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/documents/{doc_id}/file")
def get_document_file(doc_id: str):
    _sync_registry()
    resolved = resolve_source_name(doc_id) or Path(doc_id).name
    path = (DOCUMENTS_PATH / Path(resolved).name).resolve()
    docs_root = DOCUMENTS_PATH.resolve()
    if docs_root not in path.parents or not path.exists():
        raise HTTPException(status_code=404, detail="Document file not found on disk.")
    media_type, _ = mimetypes.guess_type(str(path))
    return FileResponse(
        path=path,
        media_type=media_type or "application/octet-stream",
        headers={"Content-Disposition": f'inline; filename="{path.name}"'},
    )


@app.delete("/documents/{doc_id}")
def remove_document(doc_id: str):
    _sync_registry()
    reg_doc = delete_record(doc_id)
    if reg_doc:
        stored_name = reg_doc["stored_filename"]
        count = delete_document(stored_name)
        path = DOCUMENTS_PATH / Path(stored_name).name
        path.unlink(missing_ok=True)
        return {
            "deleted_chunks": count,
            "doc_id": reg_doc["doc_id"],
            "filename": reg_doc["filename"],
            "stored_filename": stored_name,
        }

    # Fallback if a document only exists in ChromaDB
    safe_filename = Path(doc_id).name
    resolved = resolve_source_name(safe_filename) or safe_filename
    count = delete_document(resolved)
    path = DOCUMENTS_PATH / Path(resolved).name
    path.unlink(missing_ok=True)
    if count == 0:
        raise HTTPException(status_code=404, detail="Document not found in index.")
    return {"deleted_chunks": count, "filename": resolved}


# --- Search ---

@app.post("/search")
def search_endpoint(request: SearchRequest):
    _sync_registry()
    allowed_sources = matching_stored_filenames(
        workspace=request.workspace,
        tags=request.tags,
    )
    try:
        return {
            "query": request.query,
            "mode": request.mode,
            "workspace": request.workspace,
            "tags": normalize_tags(request.tags),
            "results": search(
                request.query,
                request.top_k,
                request.source,
                mode=request.mode,
                allowed_sources=allowed_sources,
            ),
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OllamaError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


# --- Persistent Chat Sessions ---

@app.post("/sessions", status_code=201)
def create_session_endpoint(request: CreateSessionRequest | None = None):
    title = request.title if request else None
    return create_session(title=title)


@app.get("/sessions")
def list_sessions_endpoint(limit: int = Query(default=50, ge=1, le=200)):
    return {"sessions": list_sessions(limit=limit)}


@app.get("/sessions/{session_id}")
def get_session_endpoint(session_id: str):
    session = get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    return session


@app.get("/sessions/{session_id}/messages")
def get_session_messages_endpoint(session_id: str):
    messages = get_session_messages(session_id)
    if messages is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    return {"session_id": session_id, "messages": messages}


@app.patch("/sessions/{session_id}")
def rename_session_endpoint(session_id: str, request: RenameSessionRequest):
    try:
        updated = rename_session(session_id, request.title)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if updated is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    return updated


@app.delete("/sessions/{session_id}")
def delete_session_endpoint(session_id: str):
    deleted = delete_session(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found.")
    return {"deleted": True, "session_id": session_id}


# --- Question Answering (Sync & SSE Stream) ---

@app.post("/ask")
def ask(request: AskRequest):
    _sync_registry()
    rolling_summary = ""
    history = request.history
    session_id = request.session_id

    if session_id:
        try:
            rolling_summary, history = build_agent_context(session_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Session not found.") from exc

    try:
        result = answer_question(
            request.question,
            history=history,
            rolling_summary=rolling_summary,
            source_filter=request.source,
            workspace=request.workspace,
            tags=request.tags,
        )
    except OllamaError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if session_id:
        append_message(
            session_id,
            "user",
            request.question,
            {
                "source": request.source,
                "workspace": request.workspace,
                "tags": normalize_tags(request.tags),
            },
        )
        append_message(
            session_id,
            "assistant",
            result["answer"],
            {
                "citations": result.get("citations", []),
                "sources": result.get("sources", []),
                "citation_stats": result.get("citation_stats", {}),
                "tool_calls": result.get("tool_calls", []),
                "steps": result.get("steps", 1),
            },
        )
        summarized = maybe_summarize_session(session_id, summarize_conversation)
        updated_session = get_session(session_id)
        result["session_id"] = session_id
        result["session_title"] = updated_session["title"] if updated_session else None
        result["session_summarized"] = summarized

    return result


@app.post("/ask/stream")
def ask_stream(request: AskRequest):
    _sync_registry()
    rolling_summary = ""
    history = request.history
    session_id = request.session_id

    if session_id:
        try:
            rolling_summary, history = build_agent_context(session_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Session not found.") from exc

    def _sse(event_dict: dict) -> str:
        return f"data: {json.dumps(event_dict, ensure_ascii=False)}\n\n"

    def event_generator():
        try:
            for event in answer_question_stream(
                request.question,
                history=history,
                rolling_summary=rolling_summary,
                source_filter=request.source,
                workspace=request.workspace,
                tags=request.tags,
            ):
                if event.get("type") == "done" and session_id:
                    data = event["data"]
                    append_message(
                        session_id,
                        "user",
                        request.question,
                        {
                            "source": request.source,
                            "workspace": request.workspace,
                            "tags": normalize_tags(request.tags),
                        },
                    )
                    append_message(
                        session_id,
                        "assistant",
                        data["answer"],
                        {
                            "citations": data.get("citations", []),
                            "sources": data.get("sources", []),
                            "citation_stats": data.get("citation_stats", {}),
                            "tool_calls": data.get("tool_calls", []),
                            "steps": data.get("steps", 1),
                        },
                    )
                    summarized = maybe_summarize_session(
                        session_id, summarize_conversation
                    )
                    updated_session = get_session(session_id)
                    data["session_id"] = session_id
                    data["session_title"] = (
                        updated_session["title"] if updated_session else None
                    )
                    data["session_summarized"] = summarized
                yield _sse(event)
        except OllamaError as exc:
            yield _sse({"type": "error", "detail": str(exc), "status": 503})
        except Exception as exc:
            yield _sse({"type": "error", "detail": str(exc), "status": 500})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# --- Specialized Structured Workflows ---

@app.post("/workflows/summarize")
def workflow_summarize(request: SummarizeWorkflowRequest):
    _sync_registry()
    try:
        return summarize_document(
            source=request.source,
            focus=request.focus,
            max_pages=request.max_pages,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OllamaError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/workflows/compare")
def workflow_compare(request: CompareWorkflowRequest):
    _sync_registry()
    try:
        return compare_documents(
            sources=request.sources,
            topic=request.topic,
            criteria=request.criteria,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OllamaError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/workflows/extract")
def workflow_extract(request: ExtractWorkflowRequest):
    _sync_registry()
    try:
        return extract_structured_data(
            source=request.source,
            instruction=request.instruction,
            columns=request.columns,
            start_page=request.start_page,
            end_page=request.end_page,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OllamaError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
