"""Tesseract OCR for scanned pages and for text inside chart images."""
from __future__ import annotations

import io
import logging
import re
import shutil
from functools import lru_cache

import pymupdf as fitz  # PyMuPDF

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def available() -> bool:
    if not shutil.which("tesseract"):
        return False
    try:
        import pytesseract  # noqa: F401
        return True
    except ImportError:
        return False


def _image(page: fitz.Page, clip=None, dpi: int = 300):
    from PIL import Image
    pix = page.get_pixmap(dpi=dpi, clip=clip)
    return Image.open(io.BytesIO(pix.tobytes("png")))


def ocr_page(page: fitz.Page) -> list[str]:
    """OCR a whole page and return paragraphs."""
    import pytesseract
    text = pytesseract.image_to_string(_image(page), config="--psm 3")
    paras = [re.sub(r"[ \t]+", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
    return [p for p in paras if len(p) > 2]


def ocr_region(page: fitz.Page, bbox) -> str:
    """OCR a figure region (chart titles, axis labels, data labels).

    For bar-style charts we also pair each category label with the number printed closest above
    it on the same x position, which turns "Airfare ... 420" into "Airfare: 420". This is a
    heuristic that works well for labelled bar charts.
    """
    import pytesseract
    try:
        img = _image(page, fitz.Rect(bbox), dpi=250)
        data = pytesseract.image_to_data(img, config="--psm 11", output_type=pytesseract.Output.DICT)
    except Exception as e:
        log.warning("OCR failed on region: %s", e)
        return ""
    words = []
    for i, txt in enumerate(data["text"]):
        txt = txt.strip()
        if txt and float(data["conf"][i]) > 30:
            words.append((txt, data["left"][i] + data["width"][i] / 2, data["top"][i] + data["height"][i] / 2,
                          data["width"][i], data["height"][i]))
    if not words:
        return ""
    raw = " ".join(w[0] for w in sorted(words, key=lambda w: (round(w[2] / 15), w[1])))
    num = lambda t: re.fullmatch(r"[-$]?\d[\d,]*(\.\d+)?%?", t) is not None
    h = img.height
    labels = [w for w in words if not num(w[0]) and re.search(r"[A-Za-z]", w[0]) and w[2] > 0.6 * h]
    pairs = []
    for lab in sorted(labels, key=lambda w: w[1]):
        above = [w for w in words if num(w[0]) and w[2] < lab[2] and abs(w[1] - lab[1]) < max(lab[3], 40)]
        if above:
            best = min(above, key=lambda w: abs(w[1] - lab[1]))
            pairs.append(f"{lab[0]}: {best[0]}")
    out = f"Text read from the figure (OCR): {raw}"
    if len(pairs) >= 2:
        out += f"\nValues aligned with category labels: {'; '.join(pairs)}"
    return out
