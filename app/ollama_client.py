import json
import re
from typing import Iterator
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


def chat(
    messages: list[dict],
    tools: list[dict] | None = None,
    temperature: float = 0.1,
) -> dict:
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


def chat_stream(
    messages: list[dict],
    tools: list[dict] | None = None,
    temperature: float = 0.1,
) -> Iterator[dict]:
    """Stream raw response objects from Ollama /api/chat."""
    payload = {
        "model": OLLAMA_CHAT_MODEL,
        "messages": messages,
        "stream": True,
        "options": {"temperature": temperature},
    }
    if tools:
        payload["tools"] = tools
    try:
        with requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json=payload,
            stream=True,
            timeout=300,
        ) as response:
            response.raise_for_status()
            for raw_line in response.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                try:
                    yield json.loads(raw_line)
                except json.JSONDecodeError:
                    continue
    except requests.RequestException as exc:
        detail = getattr(getattr(exc, "response", None), "text", str(exc))
        raise OllamaError(f"Ollama streaming request failed: {detail}") from exc


def _parse_json_payload(raw_text: str) -> dict:
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise OllamaError("Model did not return valid JSON output.")
        try:
            parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise OllamaError(f"Failed to parse structured JSON output: {exc}") from exc
    if not isinstance(parsed, dict):
        raise OllamaError("Expected a JSON object from structured output.")
    return parsed


def chat_structured(
    messages: list[dict],
    schema: dict,
    temperature: float = 0.1,
) -> dict:
    """Invoke Ollama /api/chat with structured JSON Schema output (`format`)."""
    payload = {
        "model": OLLAMA_CHAT_MODEL,
        "messages": messages,
        "stream": False,
        "format": schema,
        "options": {"temperature": temperature},
    }
    result = _post("/api/chat", payload, timeout=300)
    message = result.get("message")
    if not isinstance(message, dict):
        raise OllamaError("Ollama returned no chat message.")
    return _parse_json_payload(message.get("content", ""))
