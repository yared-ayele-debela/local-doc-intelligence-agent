import csv
from html.parser import HTMLParser
import io
from pathlib import Path
import re

import pymupdf
from docx import Document

from app.config import OCR_DPI, OCR_ENABLED

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".txt",
    ".md",
    ".pptx",
    ".csv",
    ".xlsx",
    ".html",
    ".htm",
}

_rapidocr_engine = None
_rapidocr_checked = False


def _ocr_image_bytes(png_bytes: bytes) -> str:
    """Run OCR on PNG bytes using RapidOCR if installed, else pytesseract."""
    global _rapidocr_engine, _rapidocr_checked

    if not _rapidocr_checked:
        _rapidocr_checked = True
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore
            _rapidocr_engine = RapidOCR()
        except Exception:
            _rapidocr_engine = None

    if _rapidocr_engine is not None:
        try:
            result, _ = _rapidocr_engine(png_bytes)
            if result:
                return "\n".join(str(line[1]).strip() for line in result if len(line) >= 2 and str(line[1]).strip())
        except Exception:
            pass

    try:
        import pytesseract
        from PIL import Image

        with Image.open(io.BytesIO(png_bytes)) as img:
            return pytesseract.image_to_string(img).strip()
    except Exception:
        return ""


def _ocr_pdf_page(page: pymupdf.Page, dpi: int = OCR_DPI) -> str:
    pix = page.get_pixmap(dpi=dpi)
    return _ocr_image_bytes(pix.tobytes("png"))


class _HTMLTextExtractor(HTMLParser):
    _SKIP_TAGS = {"script", "style", "noscript", "svg", "head"}
    _HEADING_LEVELS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
    _BLOCK_TAGS = {"p", "div", "section", "article", "li", "blockquote", "pre", "br", "hr"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._heading_level: int | None = None
        self._in_cell = False
        self._current_buf: list[str] = []
        self._current_row: list[str] = []
        self.lines: list[str] = []

    def _flush_buf(self) -> None:
        text = " ".join("".join(self._current_buf).split()).strip()
        self._current_buf.clear()
        if not text:
            return
        if self._heading_level is not None:
            prefix = "#" * min(4, self._heading_level)
            self.lines.append(f"{prefix} {text}")
        else:
            self.lines.append(text)

    def handle_starttag(self, tag: str, attrs) -> None:
        tag = tag.lower()
        if tag in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if tag in self._HEADING_LEVELS:
            self._flush_buf()
            self._heading_level = self._HEADING_LEVELS[tag]
        elif tag == "tr":
            self._flush_buf()
            self._current_row = []
        elif tag in {"td", "th"}:
            self._current_buf.clear()
            self._in_cell = True
        elif tag in self._BLOCK_TAGS:
            self._flush_buf()

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return
        if tag in self._HEADING_LEVELS:
            self._flush_buf()
            self._heading_level = None
        elif tag in {"td", "th"}:
            cell_text = " ".join("".join(self._current_buf).split()).strip()
            self._current_buf.clear()
            self._current_row.append(cell_text)
            self._in_cell = False
        elif tag == "tr":
            if any(self._current_row):
                self.lines.append(" | ".join(self._current_row))
            self._current_row = []
        elif tag in self._BLOCK_TAGS:
            self._flush_buf()

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        self._current_buf.append(data)

    def extract(self, html_text: str) -> str:
        self.feed(html_text)
        self.close()
        self._flush_buf()
        return "\n".join(self.lines).strip()


def _load_pdf(path: Path) -> list[dict]:
    pages: list[dict] = []
    with pymupdf.open(path) as pdf:
        for index, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            used_ocr = False
            if OCR_ENABLED and (not text or (len(text) < 15 and page.get_images())):
                ocr_text = _ocr_pdf_page(page, dpi=OCR_DPI)
                if ocr_text and len(ocr_text) > len(text):
                    text = ocr_text
                    used_ocr = True
            if text:
                pages.append({"page": index, "text": text, "ocr": used_ocr})
    return pages


def _load_docx(path: Path) -> list[dict]:
    doc = Document(path)
    parts: list[str] = []
    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style_name = (para.style.name if para.style else "") or ""
        if style_name == "Title":
            parts.append(f"# {text}")
        elif style_name.lower().startswith("heading"):
            lvl_match = re.search(r"(\d+)", style_name)
            level = min(4, max(1, int(lvl_match.group(1)))) if lvl_match else 1
            parts.append(f"{'#' * level} {text}")
        else:
            parts.append(text)
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))
    full_text = "\n".join(parts).strip()
    return [{"page": 1, "text": full_text, "ocr": False}] if full_text else []


def _load_pptx(path: Path) -> list[dict]:
    from pptx import Presentation

    prs = Presentation(str(path))
    pages: list[dict] = []
    for slide_idx, slide in enumerate(prs.slides, start=1):
        parts: list[str] = []
        title_shape = slide.shapes.title
        title_text = title_shape.text.strip() if title_shape and title_shape.has_text_frame else ""
        if title_text:
            parts.append(f"# {title_text}")

        for shape in slide.shapes:
            if shape == title_shape:
                continue
            if shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    line = para.text.strip()
                    if line:
                        parts.append(line)
            if shape.has_table:
                for row in shape.table.rows:
                    cells = [cell.text.strip() for cell in row.cells]
                    if any(cells):
                        parts.append(" | ".join(cells))

        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append(f"## Speaker Notes\n{notes}")

        slide_text = "\n".join(parts).strip()
        if slide_text:
            pages.append({
                "page": slide_idx,
                "text": slide_text,
                "ocr": False,
                "section": title_text or f"Slide {slide_idx}",
            })
    return pages


def _load_xlsx(path: Path) -> list[dict]:
    import openpyxl

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    pages: list[dict] = []
    try:
        for sheet_idx, sheet_name in enumerate(wb.sheetnames, start=1):
            ws = wb[sheet_name]
            lines = [f"# Sheet: {sheet_name}"]
            row_count = 0
            for row in ws.iter_rows(values_only=True):
                cells = [str(cell).strip() if cell is not None else "" for cell in row]
                if any(cells):
                    lines.append(" | ".join(cells))
                    row_count += 1
            if row_count > 0:
                pages.append({
                    "page": sheet_idx,
                    "text": "\n".join(lines).strip(),
                    "ocr": False,
                    "section": f"Sheet: {sheet_name}",
                })
    finally:
        wb.close()
    return pages


def _load_csv(path: Path) -> list[dict]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    reader = csv.reader(io.StringIO(raw))
    rows = []
    for row in reader:
        cells = [cell.strip() for cell in row]
        if any(cells):
            rows.append(" | ".join(cells))
    if not rows:
        return []
    title = f"# CSV: {path.stem}"
    return [{
        "page": 1,
        "text": "\n".join([title, *rows]).strip(),
        "ocr": False,
        "section": f"CSV: {path.stem}",
    }]


def _load_html(path: Path) -> list[dict]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    extractor = _HTMLTextExtractor()
    text = extractor.extract(raw)
    return [{"page": 1, "text": text, "ocr": False}] if text else []


def load_pages(path: Path) -> list[dict]:
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".pdf":
        return _load_pdf(path)
    if ext == ".docx":
        return _load_docx(path)
    if ext == ".pptx":
        return _load_pptx(path)
    if ext == ".xlsx":
        return _load_xlsx(path)
    if ext == ".csv":
        return _load_csv(path)
    if ext in {".html", ".htm"}:
        return _load_html(path)
    if ext in {".txt", ".md"}:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        return [{"page": 1, "text": text, "ocr": False}] if text else []
    raise ValueError(f"Unsupported file type: {ext}")
