"""
Reading uploaded study files for the Summary workflow (Academic Hub -> Publish -> Summary).

Supported formats:

* ``.pdf``  - text is extracted page by page with ``pypdf`` (pure Python, no system DLLs)
* ``.md`` / ``.txt`` - decoded as UTF-8 text

``read_upload`` is the single entry point used by the app. It returns an ``ExtractedDocument``
on success and raises ``UploadError`` with a short, user-friendly message otherwise. Each error
has a ``level`` (``"error"`` for files that cannot be used, ``"warning"`` for readable files
without usable text such as scanned PDFs) so the UI can choose ``st.error`` or ``st.warning``.
Technical details are logged, never shown to users.
"""

from __future__ import annotations

import io
import logging
import re
from dataclasses import dataclass, field
from pathlib import PurePath
from typing import Optional

logger = logging.getLogger("src.document_reader")

TEXT_EXTENSIONS = ("md", "txt")
PDF_EXTENSIONS = ("pdf",)
SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS + PDF_EXTENSIONS
MAX_CONTENT_CHARS = 200_000          # longer extracted text is truncated (with a warning)
PLACEHOLDER_TITLES = {"untitled", "untitled document", "document", "microsoft word - document1"}


def _human_size(n_bytes: int) -> str:
    """``5242880`` -> ``"5 MB"``, ``51200`` -> ``"50 KB"``."""
    if n_bytes >= 1024 * 1024:
        return f"{n_bytes / (1024 * 1024):g} MB"
    return f"{max(1, round(n_bytes / 1024))} KB"


class UploadError(Exception):
    """A file could not be used. ``str(error)`` is safe to show to users.

    Attributes:
        level: ``"error"`` (unusable file) or ``"warning"`` (readable, but no usable text).
        reason: short machine-readable code, e.g. ``"encrypted"`` or ``"no_text"`` (for tests/logs).
    """

    def __init__(self, message: str, reason: str, level: str = "error") -> None:
        super().__init__(message)
        self.reason = reason
        self.level = level


@dataclass
class ExtractedDocument:
    """Text extracted from an uploaded file, plus metadata for the Summary form."""
    text: str
    source_type: str                        # "pdf", "md" or "txt"
    filename: str
    pages: int = 1
    pages_with_text: int = 1
    title: Optional[str] = None             # PDF metadata title, when present
    warnings: list[str] = field(default_factory=list)

    @property
    def char_count(self) -> int:
        return len(self.text)


def file_extension(filename: str) -> str:
    """Lower-case extension without the dot (``"Notes.PDF"`` -> ``"pdf"``)."""
    return PurePath(filename or "").suffix.lower().lstrip(".")


def _clean_text(text: str) -> str:
    """Tidy extracted text: drop NUL characters, trailing spaces and runs of blank lines."""
    text = (text or "").replace("\x00", "")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _truncate(text: str, warnings: list[str]) -> str:
    if len(text) > MAX_CONTENT_CHARS:
        warnings.append(f"The text was very long, so only the first {MAX_CONTENT_CHARS:,} characters were kept.")
        return text[:MAX_CONTENT_CHARS].rstrip() + "\n\n…"
    return text


# =============================================================================
# Text files
# =============================================================================

def read_text_file(data: bytes, filename: str) -> ExtractedDocument:
    """Decode a ``.md`` / ``.txt`` upload (UTF-8, with or without BOM)."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("utf-8", errors="replace")
        logger.warning("Upload %r is not valid UTF-8; undecodable bytes were replaced", filename)
    text = _clean_text(text)
    if not text:
        raise UploadError("The file is empty. Add some text and try again.", "empty_text", level="warning")
    warnings: list[str] = []
    text = _truncate(text, warnings)
    return ExtractedDocument(text=text, source_type=file_extension(filename) or "txt",
                             filename=filename, warnings=warnings)


# =============================================================================
# PDF files
# =============================================================================

def extract_pdf_text(data: bytes, filename: str = "document.pdf", max_pages: int = 100) -> ExtractedDocument:
    """Extract selectable text from a PDF, page by page.

    Raises:
        UploadError: ``not_pdf`` / ``corrupted`` (cannot be opened), ``encrypted`` (needs a
            password), ``no_pages``, or ``no_text`` (level ``warning``: e.g. a scanned PDF whose
            pages are images).
    """
    try:
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError
    except ImportError as exc:  # pragma: no cover - depends on environment
        logger.error("pypdf is not installed: %s", exc)
        raise UploadError("PDF support is not installed on this server. "
                          "Run: python -m pip install -r requirements.txt", "missing_library") from exc

    if b"%PDF" not in data[:1024]:          # the PDF standard allows the header within the first 1 KB
        logger.warning("Upload %r does not look like a PDF (no %%PDF header)", filename)
        raise UploadError("This file is not a valid PDF. Please upload a real .pdf file.", "not_pdf")

    try:
        reader = PdfReader(io.BytesIO(data))
    except (PdfReadError, ValueError, OSError, KeyError, TypeError) as exc:
        logger.warning("Could not open PDF %r: %s: %s", filename, type(exc).__name__, exc)
        raise UploadError("This PDF could not be read — it may be damaged. Try exporting it again "
                          "or upload a .txt / .md version.", "corrupted") from exc

    if reader.is_encrypted:
        # Many PDFs are "encrypted" only with an owner password and open with an empty one.
        try:
            unlocked = reader.decrypt("")
        except Exception as exc:  # e.g. unsupported encryption algorithm
            logger.warning("Could not decrypt PDF %r: %s: %s", filename, type(exc).__name__, exc)
            unlocked = 0
        if not unlocked:
            logger.info("PDF %r is password-protected", filename)
            raise UploadError("This PDF is password-protected. Remove the password (for example, "
                              "print it to a new PDF) and upload it again.", "encrypted")

    try:
        total_pages = len(reader.pages)
    except Exception as exc:
        logger.warning("Could not count pages of PDF %r: %s: %s", filename, type(exc).__name__, exc)
        raise UploadError("This PDF could not be read — it may be damaged.", "corrupted") from exc
    if total_pages == 0:
        raise UploadError("This PDF has no pages.", "no_pages")

    warnings: list[str] = []
    to_read = min(total_pages, max_pages)
    if total_pages > max_pages:
        warnings.append(f"Only the first {max_pages} of {total_pages} pages were read.")

    page_texts: list[str] = []
    failed_pages = 0
    for number in range(to_read):
        try:
            page_text = _clean_text(reader.pages[number].extract_text() or "")
        except Exception as exc:  # one bad page must not lose the whole document
            failed_pages += 1
            logger.warning("Could not extract page %d of %r: %s: %s", number + 1, filename,
                           type(exc).__name__, exc)
            page_text = ""
        page_texts.append(page_text)

    with_text = [(i + 1, t) for i, t in enumerate(page_texts) if t]
    if not with_text:
        logger.info("PDF %r has %d page(s) but no extractable text", filename, total_pages)
        raise UploadError("No text could be found in this PDF. It may be a scanned document or contain "
                          "only images. Please upload a PDF with selectable text, or paste your "
                          "summary into the text box.", "no_text", level="warning")
    empty_pages = to_read - len(with_text)
    if empty_pages:
        warnings.append(f"{empty_pages} of {to_read} pages had no selectable text (for example images or "
                        "scans) and were skipped.")
    if failed_pages:
        logger.info("PDF %r: %d page(s) failed during extraction", filename, failed_pages)

    multi_page = len(with_text) > 1
    body = "\n\n---\n\n".join(f"**Page {n}**\n\n{t}" if multi_page else t for n, t in with_text)
    title = None
    try:
        meta_title = (reader.metadata or {}).get("/Title")
        cleaned = str(meta_title or "").strip()
        if cleaned and cleaned.lower() not in PLACEHOLDER_TITLES:
            title = cleaned
    except Exception:  # metadata is optional and sometimes malformed
        title = None

    text = _truncate(body, warnings)
    logger.info("Extracted %d characters from %d/%d page(s) of PDF %r",
                len(text), len(with_text), total_pages, filename)
    return ExtractedDocument(text=text, source_type="pdf", filename=filename, pages=total_pages,
                             pages_with_text=len(with_text), title=title, warnings=warnings)


# =============================================================================
# Entry point
# =============================================================================

def read_upload(filename: str, data: bytes, max_bytes: int, max_pdf_pages: int = 100) -> ExtractedDocument:
    """Validate an uploaded file and return its text.

    Checks, in order: supported extension, non-empty, size limit; then reads it as PDF or text.

    Raises:
        UploadError: with a user-friendly message (see ``extract_pdf_text``) or ``unsupported``,
            ``empty_file``, ``too_large``.
    """
    ext = file_extension(filename)
    if ext not in SUPPORTED_EXTENSIONS:
        logger.warning("Rejected upload %r: unsupported type %r", filename, ext)
        allowed = ", ".join(f".{e}" for e in SUPPORTED_EXTENSIONS)
        raise UploadError(f"Unsupported file type “.{ext or '?'}”. Please upload one of: {allowed}.",
                          "unsupported")
    if not data:
        raise UploadError("The uploaded file is empty (0 bytes).", "empty_file")
    if len(data) > max_bytes:
        raise UploadError(f"The file is larger than {_human_size(max_bytes)}. "
                          "Please upload a smaller file.", "too_large")
    if ext in PDF_EXTENSIONS:
        return extract_pdf_text(data, filename, max_pages=max_pdf_pages)
    return read_text_file(data, filename) 