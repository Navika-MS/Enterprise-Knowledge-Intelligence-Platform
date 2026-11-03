"""Table helpers: row -> markdown conversion.

Tables are kept whole (or split by rows with the header repeated) so that a row's
values never get separated from their column names and units.
"""
from __future__ import annotations

import re


def _clean(cell) -> str:
    if cell is None:
        return ""
    return re.sub(r"\s+", " ", str(cell)).strip().replace("|", "/")


def rows_to_markdown(rows: list[list]) -> str:
    rows = [[_clean(c) for c in r] for r in rows if r and any(_clean(c) for c in r)]
    if len(rows) < 2:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    header, body = rows[0], rows[1:]
    # carry merged (empty) first-column cells down so every row is self-describing
    for i in range(1, len(body)):
        if not body[i][0] and body[i - 1][0]:
            body[i][0] = body[i - 1][0]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * width]
    lines += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(lines)


def split_markdown_table(md: str, max_rows: int) -> list[str]:
    """Split a long markdown table into pieces that each repeat the header."""
    lines = md.split("\n")
    head_idx = next((i for i, l in enumerate(lines) if l.startswith("|---") or l.startswith("|--")), None)
    if head_idx is None:
        return [md]
    prefix, rows = lines[: head_idx + 1], lines[head_idx + 1:]
    if len(rows) <= max_rows:
        return [md]
    return ["\n".join(prefix + rows[i:i + max_rows]) for i in range(0, len(rows), max_rows)]


# ---- optional: Docling (TABLE_ENGINE=docling) --------------------------------------------
# Docling's table model handles merged cells and borderless tables better than pdfplumber,
# but it is a large download and takes seconds per page on a CPU, so it is opt-in.

_converter = None


def docling_tables(path) -> dict[int, list[tuple[tuple, list[list[str]]]]]:
    """{page_no: [(bbox top-left origin, rows)]}. Raises ImportError if docling is not installed."""
    global _converter
    if _converter is None:
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import DocumentConverter, PdfFormatOption
        opts = PdfPipelineOptions()
        opts.do_ocr = False                 # we OCR scanned pages ourselves
        opts.do_table_structure = True
        _converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
    doc = _converter.convert(str(path)).document
    out: dict[int, list] = {}
    for table in doc.tables:
        try:
            df = table.export_to_dataframe(doc=doc)
        except TypeError:                   # older docling versions
            df = table.export_to_dataframe()
        rows = [[str(c) for c in df.columns]] + [[str(v) for v in r] for r in df.values.tolist()]
        if not table.prov or len(rows) < 2:
            continue
        prov = table.prov[0]
        page_h = doc.pages[prov.page_no].size.height
        b = prov.bbox.to_top_left_origin(page_height=page_h)
        out.setdefault(prov.page_no, []).append(((b.l, b.t, b.r, b.b), rows))
    return out
