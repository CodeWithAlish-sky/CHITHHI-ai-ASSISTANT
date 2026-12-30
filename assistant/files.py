"""Read text from PDF, Word, Excel, CSV and text files."""
import io


def read_file(name: str, data: bytes) -> str:
    ending = name.lower().rsplit(".", 1)[-1]
    if ending == "pdf":
        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages)
    if ending == "docx":
        from docx import Document
        doc = Document(io.BytesIO(data))
        rows = [" | ".join(c.text for c in row.cells) for t in doc.tables for row in t.rows]
        return "\n".join([p.text for p in doc.paragraphs] + rows)
    if ending == "xlsx":
        from openpyxl import load_workbook
        book = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
        lines = []
        for sheet in book.worksheets:
            lines.append(f"Sheet: {sheet.title}")
            for row in sheet.iter_rows(values_only=True):
                if any(v is not None for v in row):
                    lines.append(" | ".join("" if v is None else str(v) for v in row))
        return "\n".join(lines)
    return data.decode("utf-8", errors="ignore")
