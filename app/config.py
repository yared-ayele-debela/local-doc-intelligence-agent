import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "qwen3:4b")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
CHROMA_PATH = Path(os.getenv("CHROMA_PATH", "./data/chroma"))
DOCUMENTS_PATH = Path(os.getenv("DOCUMENTS_PATH", "./data/documents"))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "document_knowledge")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1100"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "180"))
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "32"))
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "8"))
MAX_AGENT_STEPS = int(os.getenv("MAX_AGENT_STEPS", "6"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))

for directory in (CHROMA_PATH, DOCUMENTS_PATH):
    directory.mkdir(parents=True, exist_ok=True)
