from collections import Counter
import hashlib
import re
import threading
from typing import Callable
import uuid
from pathlib import Path
import chromadb
import pymupdf
from docx import Document

from app.bm25 import bm25_search, reciprocal_rank_fusion, tokenize
from app.config import (
    CHROMA_PATH,
    COLLECTION_NAME,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    DOCUMENTS_PATH,
    EMBED_BATCH_SIZE,
    HYBRID_BM25_WEIGHT,
    HYBRID_RRF_K,
    HYBRID_VECTOR_WEIGHT,
    MAX_READ_PAGES,
)
from app.chunking import split_into_structured_chunks
from app.document_loader import load_pages
from app.document_registry import get_document as get_registry_document
from app.ollama_client import embed_texts

_client = chromadb.PersistentClient(path=str(CHROMA_PATH))
_collection = _client.get_or_create_collection(
    name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
)

_bm25_lock = threading.Lock()
_bm25_cache: list[dict] | None = None


def collection():
    return _collection


def invalidate_bm25_cache() -> None:
    global _bm25_cache
    with _bm25_lock:
        _bm25_cache = None


_UUID_PREFIX_RE = re.compile(r"^[a-f0-9]{32}_", re.IGNORECASE)
_NUMBERED_HEADING_RE = re.compile(
    r"^(?:section\s+)?(\d+(?:\.\d+){0,3})[\.\):]?\s+([A-Z][^\n]{2,100})$"
)
_COMMON_HEADINGS = {
    "abstract", "introduction", "background", "related work", "overview",
    "architecture", "methodology", "methods", "approach", "design",
    "implementation", "evaluation", "experiments", "results", "analysis",
    "discussion", "limitations", "future work", "conclusion", "conclusions",
    "references", "appendix", "acknowledgements", "acknowledgments",
}


def display_filename(source: str) -> str:
    return _UUID_PREFIX_RE.sub("", Path(source or "unknown").name)


def _doc_id_from_hash(file_hash: str | None, fallback_source: str = "") -> str:
    if file_hash:
        return str(file_hash)[:12]
    if fallback_source:
        return hashlib.sha256(fallback_source.encode("utf-8")).hexdigest()[:12]
    return ""


def _get_bm25_corpus() -> list[dict]:
    global _bm25_cache
    with _bm25_lock:
        if _bm25_cache is not None:
            return _bm25_cache
        raw = _collection.get(include=["documents", "metadatas"])
        ids = raw.get("ids") or []
        docs = raw.get("documents") or []
        metas = raw.get("metadatas") or []
        corpus: list[dict] = []
        for chunk_id, text, metadata in zip(ids, docs, metas):
            text = text or ""
            metadata = metadata or {}
            source_name = metadata.get("source", "unknown")
            tokens = tokenize(text)
            corpus.append({
                "chunk_id": str(chunk_id),
                "doc_id": _doc_id_from_hash(metadata.get("file_hash"), source_name),
                "text": text,
                "source": source_name,
                "page": metadata.get("page", "?"),
                "chunk_index": metadata.get("chunk_index", -1),
                "section": metadata.get("section", ""),
                "term_freqs": Counter(tokens),
                "doc_len": len(tokens),
            })
        _bm25_cache = corpus
        return _bm25_cache


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_source_name(source: str | None) -> str | None:
    """Resolve a doc_id, exact stored filename, or display filename against indexed docs."""
    if not source:
        return None
    raw = str(source).strip()
    reg_doc = get_registry_document(raw)
    if reg_doc:
        return reg_doc["stored_filename"]

    cleaned = Path(raw).name
    indexed = [doc["filename"] for doc in list_indexed_documents()]
    if cleaned in indexed:
        return cleaned

    lower = cleaned.lower()
    exact_ci = [name for name in indexed if name.lower() == lower]
    if len(exact_ci) == 1:
        return exact_ci[0]

    # Match original filename stripped of the `<uuid>_` prefix when unique.
    suffix_matches = [
        name for name in indexed
        if name.lower().endswith(f"_{lower}")
    ]
    if len(suffix_matches) == 1:
        return suffix_matches[0]
    return cleaned


def index_file(
    path: Path,
    progress_callback: Callable[[str], None] | None = None,
) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    file_hash = _file_hash(path)

    existing = _collection.get(where={"file_hash": file_hash}, include=["metadatas"])
    if existing["ids"]:
        metas = existing.get("metadatas") or []
        existing_source = metas[0].get("source", path.name) if metas else path.name
        pages_set = {m.get("page") for m in metas if isinstance(m.get("page"), int)}
        return {
            "doc_id": _doc_id_from_hash(file_hash, existing_source),
            "filename": existing_source,
            "status": "already_indexed",
            "chunks": len(existing["ids"]),
            "page_count": len(pages_set) or 1,
            "ocr_pages": 0,
            "file_hash": file_hash,
        }

    old = _collection.get(where={"source": path.name}, include=["metadatas"])
    if old["ids"]:
        _collection.delete(ids=old["ids"])

    if progress_callback:
        progress_callback("Extracting pages and running OCR if needed...")
    pages = load_pages(path)
    ocr_pages = sum(1 for p in pages if p.get("ocr"))
    page_count = len(pages)

    records = []
    carry_section = ""
    for page_data in pages:
        default_sec = page_data.get("section") or carry_section
        structured_chunks = split_into_structured_chunks(
            page_data["text"], CHUNK_SIZE, CHUNK_OVERLAP, default_section=default_sec
        )
        for chunk_index, item in enumerate(structured_chunks):
            section_title = item.get("section", "") or default_sec
            if section_title:
                carry_section = section_title
            records.append({
                "text": item["text"],
                "metadata": {
                    "source": path.name,
                    "page": int(page_data["page"]),
                    "chunk_index": int(chunk_index),
                    "section": section_title,
                    "ocr": bool(page_data.get("ocr", False)),
                    "file_hash": file_hash,
                },
            })

    if not records:
        return {
            "doc_id": _doc_id_from_hash(file_hash, path.name),
            "filename": path.name,
            "status": "no_text_found",
            "chunks": 0,
            "page_count": 0,
            "ocr_pages": 0,
            "file_hash": file_hash,
        }

    total_chunks = len(records)
    count = 0
    for start in range(0, total_chunks, EMBED_BATCH_SIZE):
        if progress_callback:
            progress_callback(f"Embedding chunks {start + 1}-{min(start + EMBED_BATCH_SIZE, total_chunks)} of {total_chunks}...")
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

    invalidate_bm25_cache()
    return {
        "doc_id": _doc_id_from_hash(file_hash, path.name),
        "filename": path.name,
        "status": "indexed",
        "chunks": count,
        "page_count": page_count,
        "ocr_pages": ocr_pages,
        "file_hash": file_hash,
    }


def _resolve_source_filter(
    source: str | None = None,
    allowed_sources: list[str] | None = None,
) -> tuple[dict | None, set[str] | None, bool]:
    """Return `(chroma_where, allowed_set, is_empty)` for source + workspace/tag filters."""
    resolved_source = resolve_source_name(source) if source else None
    if allowed_sources is not None:
        allowed_set = set(allowed_sources)
        if resolved_source:
            if resolved_source not in allowed_set:
                return None, set(), True
            return {"source": resolved_source}, {resolved_source}, False
        if not allowed_set:
            return None, set(), True
        if len(allowed_set) == 1:
            only = next(iter(allowed_set))
            return {"source": only}, allowed_set, False
        return {"source": {"$in": sorted(allowed_set)}}, allowed_set, False

    if resolved_source:
        return {"source": resolved_source}, {resolved_source}, False
    return None, None, False


def vector_search(
    query: str,
    top_k: int = 8,
    source: str | None = None,
    allowed_sources: list[str] | None = None,
) -> list[dict]:
    where, _, is_empty = _resolve_source_filter(source, allowed_sources)
    if is_empty:
        return []
    if where:
        matched = _collection.get(where=where, include=[])
        available = len(matched.get("ids", []))
    else:
        available = _collection.count()
    if available == 0:
        return []
    vector = embed_texts([query])[0]
    kwargs = {
        "query_embeddings": [vector],
        "n_results": min(max(1, top_k), available),
        "include": ["documents", "metadatas", "distances"],
    }
    if where:
        kwargs["where"] = where
    result = _collection.query(**kwargs)
    hits = []
    ids = result["ids"][0]
    docs = result["documents"][0]
    metas = result["metadatas"][0]
    dists = result["distances"][0]
    for chunk_id, text, metadata, dist in zip(ids, docs, metas, dists):
        source_name = metadata.get("source", "unknown")
        hits.append({
            "chunk_id": str(chunk_id),
            "doc_id": _doc_id_from_hash(metadata.get("file_hash"), source_name),
            "text": text,
            "source": source_name,
            "filename": display_filename(source_name),
            "page": metadata.get("page", "?"),
            "chunk_index": metadata.get("chunk_index", -1),
            "section": metadata.get("section", ""),
            "distance": round(float(dist), 4),
            "retrieval_methods": ["vector"],
        })
    return hits


def keyword_search(
    query: str,
    top_k: int = 8,
    source: str | None = None,
    allowed_sources: list[str] | None = None,
) -> list[dict]:
    _, allowed_set, is_empty = _resolve_source_filter(source, allowed_sources)
    if is_empty:
        return []
    corpus = _get_bm25_corpus()
    if allowed_set is not None:
        corpus = [doc for doc in corpus if doc["source"] in allowed_set]
    hits = bm25_search(query=query, corpus=corpus, top_k=max(1, top_k))
    for hit in hits:
        hit["filename"] = display_filename(hit["source"])
    return hits


def exact_keyword_search(
    term: str,
    source: str | None = None,
    max_results: int = 15,
    case_sensitive: bool = False,
    allowed_sources: list[str] | None = None,
) -> list[dict]:
    """Exact phrase or term lookup across indexed chunks/pages."""
    needle = (term or "").strip()
    if not needle:
        raise ValueError("A non-empty search term is required.")

    _, allowed_set, is_empty = _resolve_source_filter(source, allowed_sources)
    if is_empty:
        return []
    corpus = _get_bm25_corpus()
    if allowed_set is not None:
        corpus = [doc for doc in corpus if doc["source"] in allowed_set]

    flags = 0 if case_sensitive else re.IGNORECASE
    pattern = re.compile(re.escape(needle), flags)

    matches: list[dict] = []
    for doc in corpus:
        text = doc["text"]
        found = list(pattern.finditer(text))
        if not found:
            continue
        first = found[0]
        start = max(0, first.start() - 120)
        end = min(len(text), first.end() + 160)
        snippet = re.sub(r"\s+", " ", text[start:end]).strip()
        if start > 0:
            snippet = "…" + snippet
        if end < len(text):
            snippet = snippet + "…"
        matches.append({
            "chunk_id": doc["chunk_id"],
            "doc_id": doc.get("doc_id", ""),
            "source": doc["source"],
            "filename": display_filename(doc["source"]),
            "page": doc["page"],
            "chunk_index": doc["chunk_index"],
            "section": doc.get("section", ""),
            "match_count": len(found),
            "snippet": snippet,
            "text": text,
            "retrieval_methods": ["exact_keyword"],
        })

    matches.sort(
        key=lambda item: (
            -item["match_count"],
            str(item["source"]),
            item["page"] if isinstance(item["page"], int) else 0,
            item["chunk_index"],
        )
    )
    return matches[: max(1, min(max_results, 30))]


def search(
    query: str,
    top_k: int = 8,
    source: str | None = None,
    mode: str = "hybrid",
    allowed_sources: list[str] | None = None,
) -> list[dict]:
    mode = (mode or "hybrid").strip().lower()
    if mode not in {"hybrid", "vector", "keyword"}:
        raise ValueError(f"Unsupported search mode: {mode}. Use hybrid, vector, or keyword.")

    if mode == "vector":
        return vector_search(query=query, top_k=top_k, source=source, allowed_sources=allowed_sources)
    if mode == "keyword":
        return keyword_search(query=query, top_k=top_k, source=source, allowed_sources=allowed_sources)

    candidate_k = max(top_k * 3, 20)
    vec_hits = vector_search(query=query, top_k=candidate_k, source=source, allowed_sources=allowed_sources)
    kw_hits = keyword_search(query=query, top_k=candidate_k, source=source, allowed_sources=allowed_sources)

    if not vec_hits and not kw_hits:
        return []

    fused = reciprocal_rank_fusion(
        ranked_lists=[
            ("vector", vec_hits, HYBRID_VECTOR_WEIGHT),
            ("bm25", kw_hits, HYBRID_BM25_WEIGHT),
        ],
        id_key="chunk_id",
        k=HYBRID_RRF_K,
        top_k=max(1, top_k),
    )
    for hit in fused:
        hit["filename"] = display_filename(hit["source"])
    return fused


def _get_doc_id(resolved_source: str) -> str:
    raw = _collection.get(where={"source": resolved_source}, include=["metadatas"], limit=1)
    metas = raw.get("metadatas") or []
    file_hash = metas[0].get("file_hash") if metas else None
    return _doc_id_from_hash(file_hash, resolved_source)


def _extract_heuristic_headings(pages_by_num: dict[int, str], max_entries: int) -> list[dict]:
    outline: list[dict] = []
    seen: set[tuple[str, int]] = set()
    for page_num in sorted(pages_by_num.keys()):
        for raw_line in pages_by_num[page_num].splitlines():
            line = " ".join(raw_line.split()).strip()
            if not line or len(line) > 120:
                continue
            md_match = re.match(r"^(#{1,4})\s+(.+)$", line)
            if md_match:
                level = len(md_match.group(1))
                title = md_match.group(2).strip()
            else:
                num_match = _NUMBERED_HEADING_RE.match(line)
                if num_match:
                    level = min(4, num_match.group(1).count(".") + 1)
                    title = line
                elif line.lower().rstrip(":") in _COMMON_HEADINGS:
                    level = 1
                    title = line.rstrip(":")
                else:
                    continue
            key = (title.lower(), page_num)
            if key in seen:
                continue
            seen.add(key)
            outline.append({"level": level, "title": title, "page": page_num})
            if len(outline) >= max_entries:
                return outline
    return outline


def get_document_outline(source: str, max_entries: int = 80) -> dict:
    """Return document headings/TOC and page count to guide navigation."""
    resolved_source = resolve_source_name(source)
    if not resolved_source:
        raise ValueError("A document filename is required.")

    indexed_names = {doc["filename"] for doc in list_indexed_documents()}
    if resolved_source not in indexed_names:
        raise FileNotFoundError(f"Document not found in index: {source}")

    doc_id = _get_doc_id(resolved_source)
    file_path = DOCUMENTS_PATH / Path(resolved_source).name
    ext = file_path.suffix.lower()

    outline: list[dict] = []
    outline_source = "heuristic_headings"
    total_pages = 0

    if file_path.exists() and ext == ".pdf":
        with pymupdf.open(file_path) as pdf:
            total_pages = len(pdf)
            toc = pdf.get_toc() or []
            if toc:
                outline_source = "pdf_toc"
                for item in toc[:max_entries]:
                    if len(item) >= 3:
                        outline.append({
                            "level": int(item[0]),
                            "title": str(item[1]).strip(),
                            "page": max(1, int(item[2])),
                        })
            else:
                pages_by_num = {
                    idx: page.get_text("text").strip()
                    for idx, page in enumerate(pdf, start=1)
                }
                outline = _extract_heuristic_headings(pages_by_num, max_entries)
    elif file_path.exists() and ext == ".docx":
        doc = Document(file_path)
        total_pages = 1
        for para in doc.paragraphs:
            text = para.text.strip()
            if not text:
                continue
            style_name = (para.style.name if para.style else "") or ""
            if style_name == "Title":
                outline.append({"level": 1, "title": text[:120], "page": 1})
            elif style_name.lower().startswith("heading"):
                lvl_match = re.search(r"(\d+)", style_name)
                level = int(lvl_match.group(1)) if lvl_match else 1
                outline.append({"level": level, "title": text[:120], "page": 1})
            if len(outline) >= max_entries:
                break
        if outline:
            outline_source = "docx_headings"
        else:
            all_text = "\n".join(p.text.strip() for p in doc.paragraphs if p.text.strip())
            outline = _extract_heuristic_headings({1: all_text}, max_entries)
    elif file_path.exists() and ext == ".md":
        total_pages = 1
        text = file_path.read_text(encoding="utf-8", errors="replace")
        for raw_line in text.splitlines():
            m = re.match(r"^(#{1,6})\s+(.+)$", raw_line.strip())
            if m:
                outline.append({
                    "level": len(m.group(1)),
                    "title": m.group(2).strip()[:120],
                    "page": 1,
                })
                if len(outline) >= max_entries:
                    break
        outline_source = "markdown_headings"
    elif file_path.exists() and ext in {".pptx", ".xlsx", ".csv", ".html", ".htm"}:
        loaded = load_pages(file_path)
        total_pages = len(loaded)
        pages_by_num = {int(p["page"]): p["text"] for p in loaded}
        outline = _extract_heuristic_headings(pages_by_num, max_entries)
        outline_source = f"{ext.lstrip('.')}_headings"
    else:
        # Fallback to indexed pages/chunks
        raw = _collection.get(
            where={"source": resolved_source},
            include=["documents", "metadatas"],
        )
        grouped: dict[int, list[tuple[int, str]]] = {}
        for text, meta in zip(raw.get("documents") or [], raw.get("metadatas") or []):
            page_num = int(meta.get("page", 1))
            chunk_idx = int(meta.get("chunk_index", 0))
            grouped.setdefault(page_num, []).append((chunk_idx, text or ""))
        pages_by_num = {
            p: "\n\n".join(chunk for _, chunk in sorted(items, key=lambda x: x[0]))
            for p, items in grouped.items()
        }
        total_pages = max(pages_by_num.keys()) if pages_by_num else 0
        outline = _extract_heuristic_headings(pages_by_num, max_entries)

    return {
        "doc_id": doc_id,
        "filename": display_filename(resolved_source),
        "source": resolved_source,
        "total_pages": total_pages,
        "outline_source": outline_source,
        "outline": outline,
    }


def read_document_pages(
    source: str,
    start_page: int,
    end_page: int | None = None,
    max_pages: int = MAX_READ_PAGES,
) -> dict:
    """Read full text for a page range of an indexed document."""
    resolved_source = resolve_source_name(source)
    if not resolved_source:
        raise ValueError("A document filename is required.")

    indexed_names = {doc["filename"] for doc in list_indexed_documents()}
    if resolved_source not in indexed_names:
        raise FileNotFoundError(f"Document not found in index: {source}")

    if start_page < 1:
        raise ValueError("start_page must be >= 1.")
    requested_end = start_page if end_page is None else end_page
    if requested_end < start_page:
        raise ValueError("end_page must be >= start_page.")

    truncated = False
    effective_end = requested_end
    if effective_end - start_page + 1 > max_pages:
        effective_end = start_page + max_pages - 1
        truncated = True

    # Prefer loading full clean pages from the stored document file when available.
    file_path = DOCUMENTS_PATH / Path(resolved_source).name
    pages_by_num: dict[int, str] = {}
    if file_path.exists():
        for page_data in load_pages(file_path):
            pages_by_num[int(page_data["page"])] = page_data["text"]
    else:
        raw = _collection.get(
            where={"source": resolved_source},
            include=["documents", "metadatas"],
        )
        grouped: dict[int, list[tuple[int, str]]] = {}
        for text, meta in zip(raw.get("documents") or [], raw.get("metadatas") or []):
            page_num = int(meta.get("page", 1))
            chunk_idx = int(meta.get("chunk_index", 0))
            grouped.setdefault(page_num, []).append((chunk_idx, text or ""))
        for page_num, items in grouped.items():
            items.sort(key=lambda pair: pair[0])
            pages_by_num[page_num] = "\n\n".join(chunk for _, chunk in items)

    total_pages = max(pages_by_num.keys()) if pages_by_num else 0
    selected = [
        {"page": page_num, "text": pages_by_num[page_num]}
        for page_num in range(start_page, effective_end + 1)
        if page_num in pages_by_num
    ]
    return {
        "doc_id": _get_doc_id(resolved_source),
        "filename": display_filename(resolved_source),
        "source": resolved_source,
        "total_pages": total_pages,
        "start_page": start_page,
        "end_page": effective_end,
        "truncated": truncated,
        "pages": selected,
    }


def list_indexed_documents() -> list[dict]:
    result = _collection.get(include=["metadatas"])
    grouped = {}
    for metadata in result.get("metadatas", []):
        name = metadata.get("source", "unknown")
        page = metadata.get("page")
        file_hash = metadata.get("file_hash")
        item = grouped.setdefault(
            name,
            {
                "doc_id": _doc_id_from_hash(file_hash, name),
                "file_hash": file_hash or "",
                "filename": name,
                "display_name": display_filename(name),
                "chunks": 0,
                "pages": set(),
            },
        )
        item["chunks"] += 1
        if isinstance(page, int):
            item["pages"].add(page)
    docs = []
    for item in grouped.values():
        docs.append({
            "doc_id": item["doc_id"],
            "file_hash": item["file_hash"],
            "filename": item["filename"],
            "display_name": item["display_name"],
            "chunks": item["chunks"],
            "pages": len(item["pages"]),
        })
    return sorted(docs, key=lambda item: item["filename"].lower())


def delete_document(filename: str) -> int:
    resolved = resolve_source_name(filename) or filename
    result = _collection.get(where={"source": resolved}, include=["metadatas"])
    ids = result.get("ids", [])
    if ids:
        _collection.delete(ids=ids)
        invalidate_bm25_cache()
    return len(ids)
