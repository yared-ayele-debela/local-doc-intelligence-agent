from collections import Counter
import math
import re

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase terms, indexing compound tokens and subparts."""
    tokens: list[str] = []
    for match in _TOKEN_RE.findall(text.lower()):
        tokens.append(match)
        if "-" in match or "_" in match:
            parts = [p for p in re.split(r"[-_]+", match) if p]
            if len(parts) > 1:
                tokens.extend(parts)
    return tokens


def bm25_search(
    query: str,
    corpus: list[dict],
    top_k: int = 8,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[dict]:
    """Rank corpus entries with Okapi BM25.

    Each corpus item must contain:
      - ``term_freqs``: Counter[str, int]
      - ``doc_len``: int
    plus any payload fields to copy into results.
    """
    query_tokens = tokenize(query)
    if not query_tokens or not corpus or top_k <= 0:
        return []

    n_docs = len(corpus)
    avg_dl = sum(doc["doc_len"] for doc in corpus) / n_docs if n_docs else 0.0
    if avg_dl == 0.0:
        return []

    unique_q = list(dict.fromkeys(query_tokens))
    df: dict[str, int] = {
        term: sum(1 for doc in corpus if doc["term_freqs"].get(term, 0) > 0)
        for term in unique_q
    }
    idf: dict[str, float] = {
        term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
        for term, freq in df.items()
    }

    scored: list[tuple[float, dict]] = []
    for doc in corpus:
        tf_map: Counter = doc["term_freqs"]
        doc_len: int = doc["doc_len"]
        if doc_len == 0:
            continue
        score = 0.0
        denom_norm = k1 * (1.0 - b + b * (doc_len / avg_dl))
        for term in query_tokens:
            tf = tf_map.get(term, 0)
            if tf == 0:
                continue
            score += idf[term] * (tf * (k1 + 1.0)) / (tf + denom_norm)
        if score > 0.0:
            scored.append((score, doc))

    scored.sort(key=lambda item: item[0], reverse=True)
    results: list[dict] = []
    for score, doc in scored[:top_k]:
        results.append({
            "chunk_id": doc["chunk_id"],
            "doc_id": doc.get("doc_id", ""),
            "text": doc["text"],
            "source": doc["source"],
            "page": doc["page"],
            "chunk_index": doc["chunk_index"],
            "section": doc.get("section", ""),
            "bm25_score": round(score, 4),
            "retrieval_methods": ["bm25"],
        })
    return results


def reciprocal_rank_fusion(
    ranked_lists: list[tuple[str, list[dict], float]],
    id_key: str = "chunk_id",
    k: int = 60,
    top_k: int = 8,
) -> list[dict]:
    """Fuse multiple ranked result lists with weighted Reciprocal Rank Fusion.

    ``ranked_lists`` is a sequence of ``(method_name, hits, weight)``.
    """
    fused: dict[str, dict] = {}
    scores: dict[str, float] = {}

    for method_name, hits, weight in ranked_lists:
        if weight <= 0:
            continue
        for rank, hit in enumerate(hits, start=1):
            doc_id = str(hit[id_key])
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (k + rank)
            if doc_id not in fused:
                entry = {
                    "chunk_id": doc_id,
                    "doc_id": hit.get("doc_id", ""),
                    "text": hit["text"],
                    "source": hit["source"],
                    "page": hit["page"],
                    "chunk_index": hit["chunk_index"],
                    "section": hit.get("section", ""),
                    "retrieval_methods": [],
                }
                fused[doc_id] = entry
            entry = fused[doc_id]
            if not entry.get("doc_id") and hit.get("doc_id"):
                entry["doc_id"] = hit["doc_id"]
            if not entry.get("section") and hit.get("section"):
                entry["section"] = hit["section"]
            if method_name not in entry["retrieval_methods"]:
                entry["retrieval_methods"].append(method_name)
            if "distance" in hit and hit["distance"] is not None:
                entry["distance"] = hit["distance"]
            if "bm25_score" in hit and hit["bm25_score"] is not None:
                entry["bm25_score"] = hit["bm25_score"]

    ordered_ids = sorted(scores.keys(), key=lambda key: scores[key], reverse=True)
    results: list[dict] = []
    for doc_id in ordered_ids[:top_k]:
        entry = fused[doc_id]
        entry["rrf_score"] = round(scores[doc_id], 6)
        results.append(entry)
    return results
