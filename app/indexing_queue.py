from pathlib import Path
import queue
import threading

from app.document_registry import get_document, update_status
from app.vector_store import index_file


class IndexingQueue:
    """Single-worker background indexing queue to prevent blocking HTTP uploads."""

    def __init__(self) -> None:
        self._queue: queue.Queue[tuple[str, Path, threading.Event]] = queue.Queue()
        self._worker_lock = threading.Lock()
        self._worker_started = False

    def _ensure_worker(self) -> None:
        with self._worker_lock:
            if self._worker_started:
                return
            thread = threading.Thread(
                target=self._worker_loop,
                name="docintel-indexing-worker",
                daemon=True,
            )
            thread.start()
            self._worker_started = True

    def _run_job(self, doc_id: str, path: Path) -> None:
        # Skip if document was deleted while queued
        if get_document(doc_id) is None or not path.exists():
            return

        update_status(
            doc_id,
            "indexing",
            progress_message="Extracting text and headings...",
            error_message="",
        )

        def _on_progress(message: str) -> None:
            update_status(doc_id, "indexing", progress_message=message)

        try:
            result = index_file(path, progress_callback=_on_progress)
        except Exception as exc:
            path.unlink(missing_ok=True)
            update_status(
                doc_id,
                "failed",
                progress_message="Indexing failed",
                error_message=str(exc),
            )
            return

        status = result.get("status", "indexed")
        if status == "no_text_found":
            path.unlink(missing_ok=True)
            update_status(
                doc_id,
                "no_text_found",
                page_count=0,
                chunk_count=0,
                ocr_pages=0,
                progress_message="No readable text found",
                error_message="No selectable text or OCR text could be extracted.",
            )
            return

        ocr_pages = int(result.get("ocr_pages", 0))
        chunks = int(result.get("chunks", 0))
        pages = int(result.get("page_count", 0))
        done_msg = (
            f"Indexed {chunks} chunks across {pages} page(s)"
            + (f" ({ocr_pages} via OCR)" if ocr_pages else "")
        )
        update_status(
            doc_id,
            "indexed",
            page_count=pages,
            chunk_count=chunks,
            ocr_pages=ocr_pages,
            progress_message=done_msg,
            error_message="",
        )

    def _worker_loop(self) -> None:
        while True:
            doc_id, path, done_event = self._queue.get()
            try:
                self._run_job(doc_id, path)
            finally:
                done_event.set()
                self._queue.task_done()

    def enqueue(self, doc_id: str, path: Path) -> threading.Event:
        """Schedule a document for background indexing and return a completion event."""
        self._ensure_worker()
        done_event = threading.Event()
        self._queue.put((doc_id, Path(path), done_event))
        return done_event

    def pending_count(self) -> int:
        return self._queue.qsize()


indexing_queue = IndexingQueue()
