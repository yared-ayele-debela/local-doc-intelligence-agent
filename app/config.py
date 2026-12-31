import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "qwen3:4b")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
CHROMA_PATH = Path(os.getenv("CHROMA_PATH", "./data/chroma"))
DOCUMENTS_PATH = Path(os.getenv("DOCUMENTS_PATH", "./data/documents"))
SESSIONS_DB_PATH = Path(os.getenv("SESSIONS_DB_PATH", "./data/sessions.db"))
DOCUMENTS_DB_PATH = Path(os.getenv("DOCUMENTS_DB_PATH", "./data/documents.db"))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "document_knowledge")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1100"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "180"))
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "32"))
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "8"))
HYBRID_RRF_K = int(os.getenv("HYBRID_RRF_K", "60"))
HYBRID_VECTOR_WEIGHT = float(os.getenv("HYBRID_VECTOR_WEIGHT", "1.0"))
HYBRID_BM25_WEIGHT = float(os.getenv("HYBRID_BM25_WEIGHT", "1.0"))
MAX_READ_PAGES = int(os.getenv("MAX_READ_PAGES", "5"))
MAX_AGENT_STEPS = int(os.getenv("MAX_AGENT_STEPS", "6"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))
OCR_ENABLED = os.getenv("OCR_ENABLED", "true").strip().lower() in {"1", "true", "yes", "on"}
OCR_DPI = int(os.getenv("OCR_DPI", "200"))
SESSION_RECENT_MESSAGES = int(os.getenv("SESSION_RECENT_MESSAGES", "6"))
SESSION_SUMMARY_THRESHOLD = int(os.getenv("SESSION_SUMMARY_THRESHOLD", "10"))

for directory in (CHROMA_PATH, DOCUMENTS_PATH, SESSIONS_DB_PATH.parent, DOCUMENTS_DB_PATH.parent):
    directory.mkdir(parents=True, exist_ok=True)
