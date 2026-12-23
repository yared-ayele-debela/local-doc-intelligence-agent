# Local Document Intelligence Agent — Agentic RAG

A local-first document Q&A backend built with **FastAPI, Ollama, ChromaDB and Python**.
It supports PDF, DOCX, TXT and Markdown ingestion, persistent vector search, an LLM agent
with tool calling, multi-step retrieval, conversation context and source citations.

## Requirements

- Python 3.10+
- Ollama installed and running
- Internet only to download packages and models; inference and retrieval run locally.

## 1. Download local models

```bash
ollama pull qwen3:4b
ollama pull nomic-embed-text
ollama serve
```

The chat model must support Ollama tool calling. If your laptop struggles with Qwen3 4B,
select a smaller compatible model and update `OLLAMA_CHAT_MODEL` in `.env`.

## 2. Install the project

```bash
cd document-intelligence-agent
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

## 3. Run the API

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs for interactive API documentation.

## 4. Upload a document

Use Swagger UI (`/docs`) or:

```bash
curl -X POST http://127.0.0.1:8000/documents/upload \
  -F "file=@./my-paper.pdf"
```

Supported formats: PDF, DOCX, TXT and Markdown. Text is extracted, chunked, embedded
locally using Ollama, and stored persistently in ChromaDB.

## 5. Ask a question

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"What is the main problem discussed in this paper?"}'
```

The response contains the answer, tool-call audit trace and number of agent iterations.

## 6. Search directly

```bash
curl -X POST http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query":"Byzantine validator fairness","top_k":8}'
```

List documents with `GET /documents`. Delete an indexed document with
`DELETE /documents/{filename}`.

## Architecture

1. **Ingestion:** PyMuPDF extracts PDF text page-by-page; python-docx extracts paragraphs
   and simple tables; TXT/Markdown are read as UTF-8.
2. **Chunking:** overlapping chunks preserve nearby context.
3. **Embedding:** `nomic-embed-text` converts chunks into vectors through Ollama.
4. **Storage:** ChromaDB persists vectors, text and metadata (`source`, `page`, hash).
5. **Agent:** Qwen3 receives tools (`search_documents`, `list_documents`) and can call
   them more than once before synthesizing an answer.
6. **Grounding:** system instructions require evidence-based answers and page citations.

## Configuration

Edit `.env`:
- `CHUNK_SIZE`: chunk character length; try 700–900 for dense lecture notes.
- `CHUNK_OVERLAP`: overlap; try 120–180.
- `RETRIEVAL_K`: number of retrieved chunks; try 8–12.
- `MAX_AGENT_STEPS`: maximum tool/think iterations.
- `MAX_UPLOAD_MB`: upload limit.

## Current limitations

- Scanned PDFs require OCR; this version extracts selectable PDF text only.
- DOCX page numbers are not stable in the file format. Page 1 is an extraction-unit label,
  not a physical page.
- Tables are simplified to text rows. Complex layouts, figures, equations and multi-column
  PDFs need layout-aware parsing.
- Retrieval currently uses semantic vector search. For stronger recall, add BM25 keyword
  retrieval + reciprocal-rank fusion and a reranker.
- Conversation history is passed by the caller. A multi-user product should store history
  server-side and associate it with authenticated user IDs.
- The API is a local development backend, not production-hardened. Add authentication,
  authorization, rate limiting, file scanning, TLS and secure storage before exposing it
  beyond localhost.
- Retrieved text is treated as untrusted evidence. For high-assurance use, add additional
  prompt-injection isolation and validate citations against retrieved chunks.

## Suggested evaluation questions

1. What is the central problem of this document?
2. Explain the proposed architecture step by step.
3. What assumptions does the author make?
4. Compare the two approaches discussed in the paper.
5. What limitations are identified by the authors?
6. Which page supports the claim about a specific concept?
7. Does the document contain enough evidence to answer a particular question?

## Security

Do not expose this unauthenticated API to the public internet. Uploaded documents may
contain confidential information. Keep the service bound to localhost until you add
authentication, access controls and deployment hardening.
