"""Extract page text from PDF bytes without granting access to host paths."""

import asyncio
from io import BytesIO

from pypdf import PdfReader

from ..process import run_isolated

MAX_FILE_BYTES = 5_000_000
MAX_PAGES = 500
MAX_RESULT_BYTES = 8_000_000
PARSE_TIMEOUT = 10


def _parse_pdf(content: bytes) -> list[str]:
    try:
        reader = PdfReader(BytesIO(content))
        encrypted = reader.is_encrypted
        page_count = 0 if encrypted else len(reader.pages)
    except Exception:
        raise ValueError("Invalid PDF file") from None
    if encrypted:
        raise ValueError("Encrypted PDF is not supported")
    if page_count > MAX_PAGES:
        raise ValueError(f"PDF exceeds {MAX_PAGES} pages")

    pages = []
    remaining = MAX_RESULT_BYTES
    for index in range(page_count):
        try:
            text = reader.pages[index].extract_text(extraction_mode="layout") or ""
            if not text.strip():
                text = ""
            remaining -= len(text.encode())
        except Exception:
            raise ValueError(f"Cannot extract text from PDF page {index + 1}") from None
        if remaining < 0:
            raise ValueError(f"Result exceeds {MAX_RESULT_BYTES} bytes")
        pages.append(text)
    return pages


class PDFSDK:
    def __init__(self):
        self._lock = asyncio.Lock()

    async def read_pdf(self, content: bytes) -> list[str]:
        if not isinstance(content, bytes):
            raise TypeError("read_pdf expects bytes")
        if len(content) > MAX_FILE_BYTES:
            raise ValueError("PDF file exceeds 5 MB")
        async with self._lock:
            try:
                return await run_isolated(
                    _parse_pdf, content, timeout=PARSE_TIMEOUT, max_result_bytes=MAX_RESULT_BYTES
                )
            except TimeoutError:
                raise TimeoutError(f"PDF parsing exceeded {PARSE_TIMEOUT} seconds") from None
