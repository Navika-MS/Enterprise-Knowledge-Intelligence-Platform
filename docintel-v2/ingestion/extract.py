"""PDF -> list[Element].

Per page we pull out, in this order:
  1. tables     (pdfplumber) -> markdown with header row kept
  2. figures    (embedded images / vector drawings) -> caption + OCR text with label/value pairing
  3. text       (PyMuPDF blocks, minus anything inside a table or figure), with section headings tracked
  4. formulas   (text blocks that are mostly maths)
Scanned pages (almost no text layer) are OCR'd with Tesseract.

Speed: pdfplumber (the slow part) only looks at pages that have ruling lines, OCR only runs on
scanned pages and detected charts, so a text PDF is read in about a second per 10 pages.
"""
from __future__ import annotations

import logging
import re
import statistics
import time
from pathlib import Path
from typing import Callable, Optional

import pymupdf as fitz  # PyMuPDF
import pdfplumber

from config import Settings
from schemas import BBox, Element
from ingestion import ocr
from ingestion.tables import docling_tables, rows_to_markdown

log = logging.getLogger(__name__)

CAPTION_RE = re.compile(r"^\s*(figure|fig\.|chart|graph|diagram|exhibit|table)\s*\d*[:.\-]?", re.I)
MATH_CHARS = set("=+−-×*/÷^√∑Σ∫≈≤≥%()")


def _overlap_ratio(a: BBox, b: BBox) -> float:
    """Fraction of a's area that lies inside b."""
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    area = max((a[2] - a[0]) * (a[3] - a[1]), 1e-6)
    return (x1 - x0) * (y1 - y0) / area


def _is_formula(text: str) -> bool:
    t = text.strip()
    if "=" not in t or len(t.split()) > 40:
        return False
    math = sum(ch in MATH_CHARS for ch in t)
    return math >= 3 and math / max(len(t), 1) > 0.04


def _block_text(block: dict) -> str:
    lines = []
    for line in block.get("lines", []):
        lines.append("".join(span["text"] for span in line.get("spans", [])))
    return re.sub(r"[ \t]+", " ", "\n".join(lines)).strip()


def _block_style(block: dict) -> tuple[float, bool]:
    sizes, bold = [], False
    for line in block.get("lines", []):
        for span in line.get("spans", []):
            if span["text"].strip():
                sizes.append(span["size"])
                bold = bold or bool(span["flags"] & 16) or "Bold" in span.get("font", "")
    return (max(sizes) if sizes else 0.0), bold


def _body_font_size(doc: fitz.Document) -> float:
    sizes = []
    for page in doc:
        for b in page.get_text("dict")["blocks"]:
            for line in b.get("lines", []):
                for span in line.get("spans", []):
                    sizes.extend([round(span["size"], 1)] * len(span["text"].strip()))
    return statistics.median(sizes) if sizes else 10.0


def _looks_like_heading(text: str, size: float, bold: bool, body: float) -> bool:
    words = text.split()
    if not words or len(words) > 14 or text.endswith((".", ",", ";")) or "\n" in text.strip():
        return False
    if CAPTION_RE.match(text):
        return False
    return size >= body + 1.5 or (bold and len(words) <= 10)


def _find_caption(blocks: list[tuple[BBox, str]], region: BBox, prefer: str = "") -> str:
    """Nearest caption-like text block just above or below a table/figure."""
    best, best_d = "", 60.0
    for bbox, text in blocks:
        if _overlap_ratio(bbox, region) > 0.5:
            continue
        horizontally_close = bbox[0] < region[2] and bbox[2] > region[0]
        if not horizontally_close:
            continue
        d = min(abs(bbox[1] - region[3]), abs(region[1] - bbox[3]))
        is_cap = bool(CAPTION_RE.match(text)) and (not prefer or text.lower().startswith(prefer))
        if is_cap and d < best_d:
            best, best_d = text, d
    return best.replace("\n", " ")


def _figure_regions(page: fitz.Page, table_boxes: list[BBox]) -> list[BBox]:
    """Large embedded images plus clusters of vector drawings (charts drawn as paths)."""
    pw, ph = page.rect.width, page.rect.height
    regions: list[BBox] = []
    for info in page.get_image_info():
        r = fitz.Rect(info["bbox"])
        if r.width > 80 and r.height > 60 and r.width * r.height > 0.03 * pw * ph:
            regions.append((r.x0, r.y0, r.x1, r.y1))
    try:
        for r in page.cluster_drawings():
            box = (r.x0, r.y0, r.x1, r.y1)
            if r.width < 120 or r.height < 80 or any(_overlap_ratio(box, t) > 0.3 for t in table_boxes):
                continue
            if r.width * r.height > 0.6 * pw * ph:   # page borders / backgrounds
                continue
            regions.append(box)
    except Exception:  # older PyMuPDF without cluster_drawings
        pass
    # drop regions contained in another region
    regions.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    kept: list[BBox] = []
    for r in regions:
        if not any(_overlap_ratio(r, k) > 0.7 for k in kept):
            kept.append(r)
    return kept


def _has_rulings(page: fitz.Page) -> bool:
    """True if the page has at least a few line/rectangle drawings (cheap PyMuPDF check)."""
    try:
        count = 0
        for d in page.get_drawings():
            count += sum(1 for it in d["items"] if it[0] in ("l", "re"))
            if count >= 4:
                return True
    except Exception:
        return True   # can't tell: let pdfplumber look
    return False


def extract_pdf(path: Path, settings: Settings,
                progress: Optional[Callable[[str], None]] = None,
                timings: Optional[dict] = None) -> tuple[list[Element], int, list[str]]:
    """Returns (elements, page_count, warnings). progress(message, fraction 0..1).
    If a dict is passed as `timings`, it is filled with seconds per stage and page counts."""
    say = progress or (lambda msg, frac=None: None)
    tm = timings if timings is not None else {}
    for key in ("tables_s", "page_ocr_s", "figure_ocr_s"):
        tm[key] = 0.0
    tm.update(scanned_pages=0, table_pages_checked=0, figures=0)
    t_all = time.perf_counter()
    warnings: list[str] = []
    doc = fitz.open(path)
    n = len(doc)
    body = _body_font_size(doc)

    # ---- tables -------------------------------------------------------------
    tables_by_page: dict[int, list[tuple[BBox, list[list[str]]]]] = {}
    t0 = time.perf_counter()
    if settings.table_engine == "docling":
        say("Finding tables with Docling (slow mode)", 0.0)
        try:
            tables_by_page = docling_tables(path)
        except ImportError:
            warnings.append("TABLE_ENGINE=docling but docling is not installed; used the fast table reader")
        except Exception as e:
            log.warning("Docling failed (%s); using the fast table reader", e)
            warnings.append("Docling failed on this file; used the fast table reader")
    if not tables_by_page:
        # pdfplumber's line-based table finder needs ruling lines, so pages without any
        # lines/rectangles can't contain a table it would find: skip them (the big speed-up).
        candidates = [pno for pno, page in enumerate(doc, start=1) if _has_rulings(page)]
        if candidates:
            with pdfplumber.open(path) as pl:
                for i, pno in enumerate(candidates, start=1):
                    say(f"Checking tables on page {pno} ({i}/{len(candidates)})", 0.1 * i / len(candidates))
                    pl_page = pl.pages[pno - 1]
                    for t in pl_page.find_tables():
                        rows = t.extract()
                        if rows and len(rows) >= 2 and max(len(r) for r in rows) >= 2:
                            tables_by_page.setdefault(pno, []).append((tuple(t.bbox), rows))
                    pl_page.flush_cache()
        tm["table_pages_checked"] = len(candidates)
    tm["tables_s"] = round(time.perf_counter() - t0, 3)

    elements: list[Element] = []
    section = ""
    for pno, page in enumerate(doc, start=1):
        say(f"Reading page {pno}/{n}", 0.1 + 0.6 * (pno - 1) / n)
        raw_blocks = [b for b in page.get_text("dict")["blocks"] if b.get("type") == 0]
        blocks = [(tuple(b["bbox"]), _block_text(b), _block_style(b)) for b in raw_blocks]
        ph = page.rect.height
        # drop page numbers (a lone number in the top or bottom margin): they would glue onto sentences
        blocks = [b for b in blocks if b[1] and not (re.fullmatch(r"(page\s*)?\d{1,4}", b[1].strip(), re.I)
                                                     and (b[0][1] > 0.9 * ph or b[0][3] < 0.08 * ph))]
        plain = [(bb, tx) for bb, tx, _ in blocks]
        page_chars = sum(len(tx) for _, tx in plain)

        # ---- scanned page -> OCR -------------------------------------------
        if page_chars < settings.ocr_min_chars and page.get_images():
            if settings.ocr_enabled and ocr.available():
                say(f"OCR on scanned page {pno}/{n}", 0.1 + 0.6 * (pno - 1) / n)
                t0 = time.perf_counter()
                paras = ocr.ocr_page(page)
                tm["page_ocr_s"] += time.perf_counter() - t0
                tm["scanned_pages"] += 1
                for para in paras:
                    if _looks_like_heading(para, 0, True, body) and len(para.split()) <= 8:
                        section = para
                    elements.append(Element(pno, "ocr", para, section, None))
            else:
                warnings.append(f"Page {pno} looks scanned but OCR is not available")
            continue

        # Collect tables, figures and text blocks, then walk them in reading order (top to
        # bottom) so each table/figure inherits the section heading that precedes it.
        items: list[tuple[float, float, str, BBox, object]] = []
        table_boxes = [bb for bb, _ in tables_by_page.get(pno, [])]
        for bbox, rows in tables_by_page.get(pno, []):
            caption = _find_caption(plain, bbox, "table")
            md = rows_to_markdown(rows)
            if md:
                items.append((bbox[1], bbox[0], "table", bbox, (caption + "\n" if caption else "") + md))

        figure_boxes = _figure_regions(page, table_boxes)
        for fbox in figure_boxes:
            caption = _find_caption(plain, fbox)
            inner = " ".join(tx.replace("\n", " ") for bb, tx in plain if _overlap_ratio(bb, fbox) > 0.6)
            t0 = time.perf_counter()
            desc = (ocr.ocr_region(page, fbox)
                    if settings.figure_ocr and settings.ocr_enabled and ocr.available() else "")
            tm["figure_ocr_s"] += time.perf_counter() - t0
            tm["figures"] += 1
            parts = [p for p in (caption, desc, f"Labels: {inner}" if inner and inner not in desc else "") if p]
            if parts:
                items.append((fbox[1], fbox[0], "figure", fbox, "\n".join(parts)))

        occupied = table_boxes + figure_boxes
        captions = {_find_caption(plain, o) for o in occupied}
        for bbox, text, style in blocks:
            if any(_overlap_ratio(bbox, o) > 0.5 for o in occupied):
                continue
            if text.replace("\n", " ") in captions and CAPTION_RE.match(text):
                continue  # caption already attached to its table/figure
            items.append((bbox[1], bbox[0], "block", bbox, (text, style)))

        for _, _, kind, bbox, payload in sorted(items, key=lambda it: (round(it[0]), it[1])):
            if kind == "block":
                text, (size, bold) = payload
                if _looks_like_heading(text, size, bold, body):
                    section = text.replace("\n", " ")
                    continue
                etype = "formula" if _is_formula(text) else "text"
                elements.append(Element(pno, etype, text, section, bbox))
            else:
                elements.append(Element(pno, kind, payload, section, bbox))

    pages = len(doc)
    doc.close()
    tm["extract_total_s"] = round(time.perf_counter() - t_all, 3)
    tm["text_s"] = round(tm["extract_total_s"] - tm["tables_s"] - tm["page_ocr_s"] - tm["figure_ocr_s"], 3)
    tm["page_ocr_s"], tm["figure_ocr_s"] = round(tm["page_ocr_s"], 3), round(tm["figure_ocr_s"], 3)
    return elements, pages, warnings
