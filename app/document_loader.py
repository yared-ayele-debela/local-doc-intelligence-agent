from pathlib import Path
import fitz
from docx import Document

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

def load_pages(path: Path) -> list[dict]:
    ext = path.suffix.lower()
    pages = []
    if ext == ".pdf":
        with fitz.open(path) as pdf:
            for index, page in enumerate(pdf, start=1):
                text = page.get_text("text").strip()
                if text:
                    pages.append({"page": index, "text": text})
    elif ext == ".docx":
        doc = Document(path)
        parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                parts.append(" | ".join(cell.text.strip() for cell in row.cells))
        text = "\\n".join(parts)
        if text:
            pages.append({"page": 1, "text": text})
    elif ext in {".txt", ".md"}:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        if text:
            pages.append({"page": 1, "text": text})
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    return pages
