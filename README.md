# Local Document Intelligence Agent — Agentic RAG

A local-first **Document Intelligence Workspace & Agentic RAG API** built with **FastAPI, Ollama, ChromaDB, SQLite, and Python**.
Everything runs locally: multi-format document ingestion with OCR fallback, heading-aware chunking,
hybrid BM25 + semantic vector retrieval, a multi-step tool-calling agent, verified structured citations,
persistent chat sessions with rolling summarization, structured JSON workflows, and a built-in Web UI
with a side-by-side PDF/text citation viewer.

## Features

- **Web UI with Side-by-Side Citation Viewer (`/`)**: Drag-and-drop multi-file uploads, workspace & tag filtering, live streaming chat with collapsible agent tool traces, clickable inline `[filename, p. N]` citations jumping directly to the exact PDF page or highlighted extracted text, structured workflow tabs, and a Hybrid Search Explorer.
- **Multi-Format Ingestion & OCR Fallback**: Supports **PDF** (with automatic OCR fallback for scanned pages via RapidOCR or Tesseract), **DOCX**, **PPTX**, **XLSX**, **CSV**, **HTML**, **TXT**, and **Markdown**.
- **Structure-Aware Chunking**: Splits along section/heading boundaries and attaches `section` metadata to chunks, search results, and citations.
- **Document Registry, Workspaces & Tags**: Lightweight SQLite registry (`data/documents.db`) storing clean `doc_id`, original `filename`, `workspace`, `tags`, `page_count`, `ocr_pages`, `status`, and timestamps—enabling Q&A and search scoping by workspace or tag and deletion by clean `doc_id`.
- **Background Indexing Queue**: `POST /documents/upload` returns `202 Accepted` immediately with a `status_url` (`GET /documents/{doc_id}/status`) while a background worker runs OCR, chunking, and local embedding.
- **Hybrid Search (BM25 + Vector + RRF)**: Combines ChromaDB cosine similarity with Okapi BM25 keyword search via weighted Reciprocal Rank Fusion (`mode: "hybrid" | "vector" | "keyword"`).
- **Multi-Step Agent with 5 Tools**: `search_documents`, `keyword_search` (exact phrase lookup), `get_document_outline` (TOC/headings), `read_document_pages` (full surrounding page context), and `list_documents`.
- **Real-Time SSE Streaming & Verified Citations**: `POST /ask/stream` emits live tool progress and streamed answer tokens; inline `[filename, p. N]` citations are parsed and verified against retrieved chunks/pages into structured `citations` (`doc_id`, `filename`, `page`, `chunk_id`, `section`, `snippet`, `score`, `verified`).
- **Persistent Chat Sessions**: SQLite-backed sessions (`data/sessions.db`) with auto-titling and automatic rolling history summarization for long conversations.
- **Specialized Structured Workflows**: Dedicated Ollama JSON Schema endpoints for **Document Summarization**, **Side-by-Side Comparison (2–4 docs)**, and **Structured Table Extraction** (with CSV/JSON export in the UI).

## Requirements

- Python 3.10+
- [Ollama](https://ollama.com/) installed and running locally
- Optional for scanned PDF OCR: system `tesseract` (`tesseract-ocr`) or `rapidocr-onnxruntime`
- Internet is only required to install Python packages and pull Ollama models; all inference, embedding, and storage run locally.

## 1. Download local models

```bash
ollama pull qwen3:4b
ollama pull nomic-embed-text
ollama serve
```

The chat model must support Ollama tool calling (e.g., `qwen3:4b`, `llama3.2:latest`). Update `OLLAMA_CHAT_MODEL` in `.env` if you use a different model.

## 2. Install the project

```bash
cd document-intelligence-agent
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

## 3. Run the application

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

- **Web UI**: http://127.0.0.1:8000
- **Interactive Swagger API Docs**: http://127.0.0.1:8000/docs

## 4. Quick API Usage

### Upload a document (background queue)

```bash
curl -X POST http://127.0.0.1:8000/documents/upload \
  -F "file=@./my-paper.pdf" \
  -F "workspace=research" \
  -F "tags=consensus,pos"
```

Returns `202 Accepted` with `doc_id` and `status_url`. Poll `GET /documents/{doc_id}/status` until `"status": "indexed"` (or pass `?wait=true` to wait synchronously).

### Ask a question (sync or SSE stream)

```bash
# Create a persistent session
curl -X POST http://127.0.0.1:8000/sessions -H "Content-Type: application/json" -d '{}'

# Ask with workspace/tag scoping and persistent session
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"What is the main problem discussed in this paper?","workspace":"research","session_id":"<session_id>"}'
```

Use `POST /ask/stream` with the same payload for Server-Sent Events (`status`, `tool_start`, `tool_end`, `token`, `done`).

### Hybrid search & inspection

```bash
curl -X POST http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query":"Byzantine validator fairness","top_k":8,"mode":"hybrid","workspace":"research"}'
```

### Structured workflows

```bash
# Summarize a document
curl -X POST http://127.0.0.1:8000/workflows/summarize \
  -H "Content-Type: application/json" \
  -d '{"source":"my-paper.pdf","focus":"security assumptions","max_pages":10}'

# Compare 2-4 documents side by side
curl -X POST http://127.0.0.1:8000/workflows/compare \
  -H "Content-Type: application/json" \
  -d '{"sources":["paper-a.pdf","paper-b.pdf"],"topic":"validator incentives"}'

# Extract a structured table
curl -X POST http://127.0.0.1:8000/workflows/extract \
  -H "Content-Type: application/json" \
  -d '{"source":"my-paper.pdf","instruction":"Extract key metrics and assumptions","columns":["Item","Value","Context"]}'
```

## API Reference

| Group | Method & Path | Description |
| :--- | :--- | :--- |
| **UI & Health** | `GET /`, `GET /health` | Serve Web UI; check Ollama connection, model availability, doc & queue counts |
| **Documents** | `POST /documents/upload` | Upload document to background indexing queue (`202 Accepted`, optional `workspace`, `tags`, `?wait=true`) |
| | `GET /documents`, `GET /workspaces` | List documents (filter by `workspace`, `tag`, `status`); list workspaces & tags |
| | `GET /documents/{doc_id}/status` | Poll background indexing progress & OCR/chunk counts |
| | `PATCH /documents/{doc_id}` | Update document `workspace` and `tags` |
| | `GET /documents/{doc_id}/outline` | Return document TOC/headings and total page count |
| | `GET /documents/{doc_id}/pages` | Read full text of specific page range (`start_page`, `end_page`) |
| | `GET /documents/{doc_id}/file` | Serve original uploaded file inline (used by the PDF citation viewer) |
| | `DELETE /documents/{doc_id}` | Delete document from registry, ChromaDB, and disk |
| **Search & Q&A** | `POST /search` | Direct `hybrid` (RRF), `vector`, or `keyword` (BM25) search with workspace/tag filters |
| | `POST /ask`, `POST /ask/stream` | Multi-step agent Q&A (sync JSON or SSE stream) with verified structured citations |
| **Sessions** | `POST /sessions`, `GET /sessions` | Create or list persistent SQLite chat sessions |
| | `GET /sessions/{id}`, `GET /sessions/{id}/messages` | Read session metadata, rolling summary, and persisted messages |
| | `PATCH /sessions/{id}`, `DELETE /sessions/{id}` | Rename or delete a chat session |
| **Workflows** | `POST /workflows/summarize` | Structured JSON document summary with page-cited key points |
| | `POST /workflows/compare` | Side-by-side multi-document comparison matrix |
| | `POST /workflows/extract` | Structured tabular extraction with page citations |

## Project Structure

```text
app/
├── main.py                # FastAPI routes, SSE streaming, and static UI mount
├── agent.py               # Multi-step tool-calling agent, SSE stream, citation grounding
├── vector_store.py        # ChromaDB vectors, cached BM25 hybrid search, outline & page reader
├── bm25.py                # Pure-Python Okapi BM25 scorer and weighted RRF fusion
├── document_loader.py     # PDF (+ OCR), DOCX, PPTX, XLSX, CSV, HTML, TXT, MD extractors
├── chunking.py            # Overlapping and heading-aware structured chunking
├── document_registry.py   # SQLite metadata registry (doc_id, workspaces, tags, status)
├── indexing_queue.py      # Background worker queue for async document indexing
├── sessions.py            # SQLite persistent chat sessions and rolling summarization
├── workflows.py           # Structured JSON workflows (summarize, compare, extract)
├── ollama_client.py       # Ollama embeddings, chat, streaming, and JSON Schema outputs
├── config.py              # Environment configuration loader
└── static/                # Built-in Web UI (index.html, styles.css, app.js)
```

## Configuration

Edit `.env` (see `.env.example`):

- `OLLAMA_BASE_URL` / `OLLAMA_CHAT_MODEL` / `OLLAMA_EMBED_MODEL`: Ollama endpoint and models
- `CHROMA_PATH` / `DOCUMENTS_PATH` / `DOCUMENTS_DB_PATH` / `SESSIONS_DB_PATH`: local storage paths
- `CHUNK_SIZE` / `CHUNK_OVERLAP`: chunk character length and overlap (try `700–900` / `120–180` for dense notes)
- `RETRIEVAL_K` / `HYBRID_RRF_K` / `HYBRID_VECTOR_WEIGHT` / `HYBRID_BM25_WEIGHT`: hybrid retrieval tuning
- `OCR_ENABLED` / `OCR_DPI`: toggle scanned-PDF OCR fallback and render DPI (default `true` / `200`)
- `MAX_READ_PAGES` / `MAX_AGENT_STEPS` / `MAX_UPLOAD_MB`: agent and upload safety bounds
- `SESSION_RECENT_MESSAGES` / `SESSION_SUMMARY_THRESHOLD`: verbatim turn window and rolling summary trigger

## Current Limitations

- **DOCX/HTML/TXT/CSV page numbers**: these formats do not have fixed physical pages; page `1` represents the extraction unit (PPTX maps slide numbers and XLSX maps sheet indices).
- **Complex visual layouts**: multi-column PDFs, charts, embedded figures, and complex equations benefit from dedicated layout-aware vision parsers.
- **Reranking**: hybrid BM25 + vector RRF provides strong recall; adding a local cross-encoder reranker can further boost precision on very large corpora.
- **Single-user local deployment**: there is no authentication, multi-tenant isolation, or rate limiting. Keep the service bound to `127.0.0.1` until you add auth, TLS, and deployment hardening.

## Suggested Evaluation Questions

1. What is the central problem of this document?
2. Explain the proposed architecture step by step.
3. What assumptions does the author make?
4. Compare the two approaches discussed in the paper.
5. What limitations are identified by the authors?
6. Which page supports the claim about a specific concept?
7. Does the document contain enough evidence to answer a particular question?

## Security

Do not expose this unauthenticated API to the public internet. Uploaded documents may contain confidential information. Keep the service bound to localhost until you add authentication, access controls, and deployment hardening.
