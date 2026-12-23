import hashlib
import uuid
from pathlib import Path
import chromadb

from app.config import (
    CHROMA_PATH, COLLECTION_NAME, CHUNK_SIZE, CHUNK_OVERLAP,
    EMBED_BATCH_SIZE
)
from app.chunking import split_into_chunks
from app.document_loader import load_pages
from app.ollama_client import embed_texts

_client = chromadb.PersistentClient(path=str(CHROMA_PATH))
_collection = _client.get_or_create_collection(
    name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
)

def collection():
    return _collection

def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def index_file(path: Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    file_hash = _file_hash(path)

    existing = _collection.get(where={"file_hash": file_hash}, include=["metadatas"])
    if existing["ids"]:
        return {"filename": path.name, "status": "already_indexed",
                "chunks": len(existing["ids"]), "file_hash": file_hash}

    old = _collection.get(where={"source": path.name}, include=["metadatas"])
    if old["ids"]:
        _collection.delete(ids=old["ids"])

    records = []
    for page_data in load_pages(path):
        chunks = split_into_chunks(page_data["text"], CHUNK_SIZE, CHUNK_OVERLAP)
        for chunk_index, chunk in enumerate(chunks):
            records.append({
                "text": chunk,
                "metadata": {
                    "source": path.name,
                    "page": int(page_data["page"]),
                    "chunk_index": int(chunk_index),
                    "file_hash": file_hash,
                },
            })

    if not records:
        return {"filename": path.name, "status": "no_text_found",
                "chunks": 0, "file_hash": file_hash}

    count = 0
    for start in range(0, len(records), EMBED_BATCH_SIZE):
        batch = records[start:start + EMBED_BATCH_SIZE]
        texts = [item["text"] for item in batch]
        vectors = embed_texts(texts)
        _collection.add(
            ids=[str(uuid.uuid4()) for _ in batch],
            documents=texts,
            embeddings=vectors,
            metadatas=[item["metadata"] for item in batch],
        )
        count += len(batch)
    return {"filename": path.name, "status": "indexed",
            "chunks": count, "file_hash": file_hash}

def search(query: str, top_k: int = 8, source: str | None = None) -> list[dict]:
    total = _collection.count()
    if total == 0:
        return []
    vector = embed_texts([query])[0]
    kwargs = {
        "query_embeddings": [vector],
        "n_results": min(max(1, top_k), total),
        "include": ["documents", "metadatas", "distances"],
    }
    if source:
        kwargs["where"] = {"source": source}
    result = _collection.query(**kwargs)
    hits = []
    for i, text in enumerate(result["documents"][0]):
        metadata = result["metadatas"][0][i]
        hits.append({
            "text": text,
            "source": metadata.get("source", "unknown"),
            "page": metadata.get("page", "?"),
            "chunk_index": metadata.get("chunk_index", -1),
            "distance": round(float(result["distances"][0][i]), 4),
        })
    return hits

def list_indexed_documents() -> list[dict]:
    result = _collection.get(include=["metadatas"])
    grouped = {}
    for metadata in result.get("metadatas", []):
        name = metadata.get("source", "unknown")
        item = grouped.setdefault(name, {"filename": name, "chunks": 0})
        item["chunks"] += 1
    return sorted(grouped.values(), key=lambda item: item["filename"].lower())

def delete_document(filename: str) -> int:
    result = _collection.get(where={"source": filename}, include=["metadatas"])
    ids = result.get("ids", [])
    if ids:
        _collection.delete(ids=ids)
    return len(ids)
