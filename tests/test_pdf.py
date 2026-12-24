from io import BytesIO

import pytest

pypdf = pytest.importorskip("pypdf")
pytest.importorskip("pydantic_monty")

from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from banso_psa.core.plugins.code.runtime import MontyRuntime
from banso_psa.core.plugins.code.sdk import pdf


def make_pdf(*texts, encrypted=False):
    writer = pypdf.PdfWriter()
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    for text in texts:
        page = writer.add_blank_page(width=300, height=300)
        if text:
            page["/Resources"][NameObject("/Font")] = DictionaryObject({NameObject("/F1"): font})
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf 20 200 Td ({text}) Tj ET".encode())
            page[NameObject("/Contents")] = stream
    if encrypted:
        writer.encrypt("password")
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


async def test_read_pdf_in_monty():
    async def get(url):
        return {"content": make_pdf("First", "", "Last")}

    async with MontyRuntime.open({"get": get, "read_pdf": pdf.PDFSDK().read_pdf}) as runtime:
        ok, output = await runtime.execute(
            'response = await get("url")\n'
            'pages = await read_pdf(response["content"])\n'
            'print(pages)'
        )
        assert ok and output.content == "['First', '', 'Last']\n"
        assert output.sdk_calls[-1]["result_length"] == 3
        ok, output = await runtime.execute(
            'try:\n    await read_pdf(b"bad")\nexcept ValueError as e:\n    print(e)\n'
            'print(pages[2])'
        )
        assert ok and output.content == "Invalid PDF file\nLast\n"


async def test_pdf_limits(monkeypatch):
    sdk = pdf.PDFSDK()
    with pytest.raises(TypeError, match="bytes"):
        await sdk.read_pdf("file.pdf")
    with pytest.raises(ValueError, match="5 MB"):
        await sdk.read_pdf(bytes(pdf.MAX_FILE_BYTES + 1))
    with pytest.raises(ValueError, match="Encrypted"):
        await sdk.read_pdf(make_pdf("Secret", encrypted=True))

    content = make_pdf("One", "Two")
    monkeypatch.setattr(pdf, "MAX_RESULT_BYTES", 5)
    with pytest.raises(ValueError, match="Result exceeds"):
        pdf._parse_pdf(content)
    monkeypatch.setattr(pdf, "MAX_PAGES", 1)
    with pytest.raises(ValueError, match="pages"):
        pdf._parse_pdf(content)


async def test_pdf_timeout_and_recovery(monkeypatch):
    sdk = pdf.PDFSDK()
    content = make_pdf("Text")
    with monkeypatch.context() as patch:
        patch.setattr(pdf, "PARSE_TIMEOUT", 0.01)
        with pytest.raises(TimeoutError, match="PDF parsing"):
            await sdk.read_pdf(content)
    assert await sdk.read_pdf(content) == ["Text"]
