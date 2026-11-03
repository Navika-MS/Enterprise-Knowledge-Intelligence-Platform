"""Structure-aware chunking.

- Text is grouped by (page, section) and split into ~chunk_words windows with overlap,
  so a chunk never mixes two sections or two pages (keeps citations exact).
- Tables become their own chunks; long tables are split by rows with the header repeated.
- Figures and OCR paragraphs keep their own type so the UI and evaluation can tell them apart.
- Formulas are emitted with the sentence before them, which usually explains the variables.
"""
from __future__ import annotations

from config import Settings
from schemas import BBox, Chunk, Element
from ingestion.tables import split_markdown_table


def _union(boxes: list[BBox | None]) -> BBox | None:
    boxes = [b for b in boxes if b]
    if not boxes:
        return None
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def _windows(words: list[str], size: int, overlap: int) -> list[tuple[int, int]]:
    if len(words) <= size:
        return [(0, len(words))]
    out, start = [], 0
    while start < len(words):
        end = min(start + size, len(words))
        out.append((start, end))
        if end == len(words):
            break
        start = end - overlap
    return out


def chunk_elements(elements: list[Element], doc_id: str, doc_name: str, s: Settings) -> list[Chunk]:
    chunks: list[Chunk] = []

    def add(page: int, ctype, text: str, section: str, bbox):
        text = text.strip()
        if len(text) < 3:
            return
        chunks.append(Chunk(id=f"{doc_id}:{page}:{len(chunks)}", doc_id=doc_id, doc_name=doc_name,
                            page=page, content_type=ctype, text=text, section=section, bbox=bbox))

    # group consecutive text/ocr elements that share page + section
    buffer: list[Element] = []

    def flush():
        if not buffer:
            return
        first = buffer[0]
        # keep each paragraph's bbox so a window's highlight covers only its own paragraphs
        words, owners = [], []
        for i, el in enumerate(buffer):
            w = el.text.split()
            words += w
            owners += [i] * len(w)
        for a, b in _windows(words, s.chunk_words, s.chunk_overlap_words):
            used = sorted(set(owners[a:b]))
            add(first.page, first.type, " ".join(words[a:b]), first.section,
                _union([buffer[i].bbox for i in used]))
        buffer.clear()

    prev_text = ""
    for el in elements:
        if el.type in ("text", "ocr"):
            if buffer and (buffer[0].page != el.page or buffer[0].section != el.section
                           or buffer[0].type != el.type):
                flush()
            buffer.append(el)
            prev_text = el.text
            continue
        flush()
        if el.type == "table":
            lines = el.text.split("\n")
            caption = lines[0] if lines and not lines[0].startswith("|") else ""
            md = "\n".join(lines[1:]) if caption else el.text
            for part in split_markdown_table(md, s.max_table_rows_per_chunk):
                add(el.page, "table", (f"{caption}\n" if caption else "") + part, el.section, el.bbox)
        elif el.type == "formula":
            context = " ".join(prev_text.split()[-40:])
            add(el.page, "formula", f"{el.text}\nContext: {context}" if context else el.text,
                el.section, el.bbox)
        else:  # figure
            add(el.page, el.type, el.text, el.section, el.bbox)
    flush()
    return chunks
