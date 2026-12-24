from datetime import datetime
from io import BytesIO

import pytest

openpyxl = pytest.importorskip("openpyxl")
pytest.importorskip("pydantic_monty")

from banso_psa.core.plugins.code.runtime import MontyRuntime
from banso_psa.core.plugins.code.sdk import excel


@pytest.fixture
def content():
    book = openpyxl.Workbook()
    book.active.append(["Name", "Value", "Date"])
    book.active.append(["茶", 1.5, datetime(2025, 1, 2, 14, 30)])
    book.create_sheet("Notes").append([True, None, "=1+1"])
    stream = BytesIO()
    book.save(stream)
    return stream.getvalue()


async def test_read_excel_in_monty(content):
    async def get(url):
        return {"content": content}

    async with MontyRuntime.open({"get": get, "read_excel": excel.ExcelSDK().read_excel}) as runtime:
        ok, output = await runtime.execute(
            'response = await get("url")\n'
            'sheets = await read_excel(response["content"])\n'
            'print(sheets["Sheet"][1][0], sheets["Sheet"][1][1], sheets["Sheet"][1][2])\n'
            'print(sheets["Notes"][0])'
        )
        assert ok and output.content == "茶 1.5 2025-01-02T14:30:00\n[True, None, None]\n"
        ok, output = await runtime.execute(
            'try:\n    await read_excel(b"bad")\nexcept ValueError as e:\n    print(e)\n'
            'print(sheets["Sheet"][0][0])'
        )
        assert ok and output.content == "Invalid XLSX file\nName\n"


async def test_large_result_and_recovery_after_timeout(content, monkeypatch):
    sdk = excel.ExcelSDK()
    with monkeypatch.context() as patch:
        patch.setattr(excel, "PARSE_TIMEOUT", 0.01)
        with pytest.raises(TimeoutError, match="XLSX parsing"):
            await sdk.read_excel(content)

    book = openpyxl.Workbook()
    for _ in range(300):
        book.active.append(["x" * 30_000])
    stream = BytesIO()
    book.save(stream)
    with pytest.raises(ValueError, match="8000000 bytes"):
        await sdk.read_excel(stream.getvalue())
    assert (await sdk.read_excel(content))["Sheet"][0][0] == "Name"


async def test_excel_limits(content, monkeypatch):
    sdk = excel.ExcelSDK()
    with pytest.raises(TypeError):
        await sdk.read_excel("file.xlsx")
    with pytest.raises(ValueError, match="5 MB"):
        await sdk.read_excel(bytes(excel.MAX_FILE_BYTES + 1))
    monkeypatch.setattr(excel, "MAX_CELLS", 8)
    with pytest.raises(ValueError, match="cells"):
        excel._parse_excel(content)
    monkeypatch.setattr(excel, "MAX_UNPACKED_BYTES", 1)
    with pytest.raises(ValueError, match="Uncompressed"):
        excel._parse_excel(content)
