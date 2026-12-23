from pathlib import Path
import uuid
import requests

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel, Field

from app.config import DOCUMENTS_PATH, MAX_UPLOAD_MB
from app.document_loader import SUPPORTED_EXTENSIONS
from app.vector_store import index_file, search, list_indexed_documents, delete_document
from app.agent import answer_question
from app.ollama_client import _post, OllamaError

app = FastAPI(
    title="Local Document Intelligence Agent",
    version="1.0.0",
    description="Agentic RAG API powered by Ollama and ChromaDB."
)

class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=5000)
    history: list[dict] = Field(default_factory=list)

class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=2000)
    top_k: int = Field(default=8, ge=1, le=30)
    source: str | None = None

@app.get("/health")
def health():
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=10)
        response.raise_for_status()
        ollama_status = "connected"
    except Exception:
        ollama_status = "unavailable"
    return {
        "status": "ok",
        "ollama": ollama_status,
        "indexed_documents": len(list_indexed_documents())
    }

@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    filename = Path(file.filename or "").name
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported extension. Allowed: {sorted(SUPPORTED_EXTENSIONS)}"
        )
    content = await file.read()
    if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File exceeds upload size limit.")

    safe_name = f"{uuid.uuid4().hex}_{filename}"
    destination = DOCUMENTS_PATH / safe_name
    destination.write_bytes(content)
    try:
        return index_file(destination)
    except Exception as exc:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

@app.get("/documents")
def documents():
    return {"documents": list_indexed_documents()}

@app.delete("/documents/{filename}")
def remove_document(filename: str):
    safe_filename = Path(filename).name
    count = delete_document(safe_filename)
    path = DOCUMENTS_PATH / safe_filename
    if path.exists():
        path.unlink()
    if count == 0:
        raise HTTPException(status_code=404, detail="Document not found in index.")
    return {"deleted_chunks": count, "filename": safe_filename}

@app.post("/search")
def search_endpoint(request: SearchRequest):
    try:
        return {"query": request.query,
                "results": search(request.query, request.top_k, request.source)}
    except OllamaError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

@app.post("/ask")
def ask(request: AskRequest):
    try:
        return answer_question(request.question, request.history)
    except OllamaError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
