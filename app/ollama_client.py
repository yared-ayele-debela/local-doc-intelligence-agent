import requests
from app.config import OLLAMA_BASE_URL, OLLAMA_CHAT_MODEL, OLLAMA_EMBED_MODEL

class OllamaError(RuntimeError):
    pass

def _post(path: str, payload: dict, timeout: int = 300) -> dict:
    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}{path}", json=payload, timeout=timeout
        )
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        detail = getattr(getattr(exc, "response", None), "text", str(exc))
        raise OllamaError(f"Ollama request failed: {detail}") from exc

def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    result = _post(
        "/api/embed",
        {"model": OLLAMA_EMBED_MODEL, "input": texts},
        timeout=180,
    )
    embeddings = result.get("embeddings")
    if not embeddings or len(embeddings) != len(texts):
        raise OllamaError("Ollama returned an unexpected embedding response.")
    return embeddings

def chat(messages: list[dict], tools: list[dict] | None = None,
         temperature: float = 0.1) -> dict:
    payload = {
        "model": OLLAMA_CHAT_MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature},
    }
    if tools:
        payload["tools"] = tools
    result = _post("/api/chat", payload, timeout=300)
    message = result.get("message")
    if not isinstance(message, dict):
        raise OllamaError("Ollama returned no chat message.")
    return message
