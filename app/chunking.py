import re

_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")
_NUMBERED_HEADING_RE = re.compile(
    r"^(?:section\s+)?(\d+(?:\.\d+){0,3})[\.\):]?\s+([A-Z][^\n]{2,100})$"
)
_COMMON_HEADINGS = {
    "abstract", "introduction", "background", "related work", "overview",
    "architecture", "methodology", "methods", "approach", "design",
    "implementation", "evaluation", "experiments", "results", "analysis",
    "discussion", "limitations", "future work", "conclusion", "conclusions",
    "references", "appendix", "acknowledgements", "acknowledgments",
    "speaker notes",
}


def detect_heading(line: str) -> str | None:
    """Return clean heading title if a line looks like a section heading."""
    cleaned = " ".join((line or "").split()).strip()
    if not cleaned or len(cleaned) > 120:
        return None
    md = _MD_HEADING_RE.match(cleaned)
    if md:
        return md.group(2).strip()
    num = _NUMBERED_HEADING_RE.match(cleaned)
    if num:
        return cleaned
    if cleaned.lower().rstrip(":") in _COMMON_HEADINGS:
        return cleaned.rstrip(":")
    return None


def split_into_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("CHUNK_SIZE must be greater than 0.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("CHUNK_OVERLAP must be >= 0 and smaller than CHUNK_SIZE.")

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = max(
                text.rfind("\n", start + chunk_size // 2, end),
                text.rfind(". ", start + chunk_size // 2, end),
                text.rfind("? ", start + chunk_size // 2, end),
                text.rfind("! ", start + chunk_size // 2, end),
            )
            if boundary > start:
                end = boundary + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


def split_into_structured_chunks(
    text: str,
    chunk_size: int,
    overlap: int,
    default_section: str = "",
) -> list[dict]:
    """Split text along heading boundaries and attach section metadata to each chunk."""
    if chunk_size <= 0:
        raise ValueError("CHUNK_SIZE must be greater than 0.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("CHUNK_OVERLAP must be >= 0 and smaller than CHUNK_SIZE.")

    normalized = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return []

    sections: list[tuple[str, list[str]]] = []
    current_section = default_section.strip()
    current_lines: list[str] = []

    for raw_line in normalized.splitlines():
        heading = detect_heading(raw_line)
        if heading is not None:
            if current_lines:
                sections.append((current_section, current_lines))
                current_lines = []
            current_section = heading
            current_lines.append(raw_line)
        else:
            current_lines.append(raw_line)

    if current_lines:
        sections.append((current_section, current_lines))

    results: list[dict] = []
    for sec_title, sec_lines in sections:
        sec_text = "\n".join(sec_lines).strip()
        for chunk_text in split_into_chunks(sec_text, chunk_size, overlap):
            results.append({
                "text": chunk_text,
                "section": sec_title,
            })
    return results
