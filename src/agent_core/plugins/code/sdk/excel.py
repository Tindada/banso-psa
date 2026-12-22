"""Read XLSX bytes without granting access to host paths."""

import asyncio
from datetime import date, time, timedelta
from io import BytesIO
from zipfile import ZipFile

from openpyxl import load_workbook

from ..process import run_isolated

MAX_FILE_BYTES = 5_000_000
MAX_UNPACKED_BYTES = 50_000_000
MAX_CELLS = 100_000
MAX_RESULT_BYTES = 8_000_000
PARSE_TIMEOUT = 10

type Cell = str | int | float | bool | None
type Sheets = dict[str, list[list[Cell]]]


class _LimitError(ValueError):
    pass


def _cell(value) -> Cell:
    if isinstance(value, (date, time)):
        return value.isoformat()
    if isinstance(value, timedelta):
        return str(value)
    return value


def _parse_excel(content: bytes) -> Sheets:
    source = BytesIO(content)
    try:
        with ZipFile(source) as archive:
            if sum(entry.file_size for entry in archive.infolist()) > MAX_UNPACKED_BYTES:
                raise _LimitError("Uncompressed XLSX exceeds 50 MB")

        book = load_workbook(source, read_only=True, data_only=True, keep_links=False)
        try:
            sheets: Sheets = {}
            remaining = MAX_CELLS
            for sheet in book.worksheets:
                rows = sheets[sheet.title] = []
                for row in sheet.iter_rows(values_only=True):
                    remaining -= max(1, len(row))
                    if remaining < 0:
                        raise _LimitError(f"Workbook exceeds {MAX_CELLS} cells")
                    rows.append([_cell(value) for value in row])
            return sheets
        finally:
            book.close()
    except _LimitError as exc:
        raise ValueError(str(exc)) from None
    except Exception:
        raise ValueError("Invalid XLSX file") from None


class ExcelSDK:
    def __init__(self):
        self._lock = asyncio.Lock()

    async def read_excel(self, content: bytes) -> Sheets:
        if not isinstance(content, bytes):
            raise TypeError("read_excel expects bytes")
        if len(content) > MAX_FILE_BYTES:
            raise ValueError("XLSX file exceeds 5 MB")
        async with self._lock:
            try:
                return await run_isolated(
                    _parse_excel, content, timeout=PARSE_TIMEOUT, max_result_bytes=MAX_RESULT_BYTES
                )
            except TimeoutError:
                raise TimeoutError(f"XLSX parsing exceeded {PARSE_TIMEOUT} seconds") from None
