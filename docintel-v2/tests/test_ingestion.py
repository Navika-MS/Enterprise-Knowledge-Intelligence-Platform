import pytest

from ingestion import ocr
from chunking.chunker import chunk_elements
from ingestion.extract import extract_pdf
from conftest import SAMPLES


def chunks_for(name, settings):
    els, pages, _ = extract_pdf(SAMPLES / name, settings)
    return chunk_elements(els, "doc", name, settings), pages


def test_tables_keep_headers_units_and_pages(settings):
    chunks, pages = chunks_for("expense_policy_2024.pdf", settings)
    assert pages == 4
    tables = [c for c in chunks if c.content_type == "table"]
    per_diem = next(c for c in tables if "Tier 2" in c.text)
    assert per_diem.page == 2 and "Hotel cap (USD/night)" in per_diem.text and "| Tier 2 |" in per_diem.text
    assert per_diem.section.startswith("2. Accommodation")


def test_formula_and_sections(settings):
    chunks, _ = chunks_for("financial_procedures.pdf", settings)
    f = next(c for c in chunks if c.content_type == "formula")
    assert "Budget variance" in f.text and f.page == 3


@pytest.mark.skipif(not ocr.available(), reason="tesseract not installed")
def test_scanned_pages_are_ocrd(settings):
    chunks, _ = chunks_for("it_security_memo_scanned.pdf", settings)
    assert all(c.content_type == "ocr" for c in chunks)
    assert any("90 days" in c.text and c.page == 1 for c in chunks)
    assert any("7 years" in c.text and c.page == 2 for c in chunks)


@pytest.mark.skipif(not ocr.available(), reason="tesseract not installed")
def test_chart_values_are_searchable(settings):
    chunks, _ = chunks_for("expense_policy_2024.pdf", settings)
    fig = next(c for c in chunks if c.content_type == "figure")
    assert fig.page == 4 and "Hotels: 310" in fig.text


def test_fast_mode_skips_pages_without_rulings_and_reports_progress(settings):
    import pymupdf as fitz
    from ingestion.extract import _has_rulings
    with fitz.open(SAMPLES / "employee_handbook.pdf") as doc:
        flags = [_has_rulings(p) for p in doc]
    assert any(flags) and not all(flags)    # text-only pages never reach pdfplumber
    seen = []
    extract_pdf(SAMPLES / "expense_policy_2024.pdf", settings, lambda m, f=None: seen.append(f))
    fracs = [f for f in seen if f is not None]
    assert fracs == sorted(fracs) and fracs[-1] <= 0.7


def test_docling_opt_in_falls_back_when_not_installed(settings, monkeypatch):
    from ingestion import extract

    def missing(path):
        raise ImportError("No module named 'docling'")
    monkeypatch.setattr(extract, "docling_tables", missing)
    s = settings.model_copy(update={"table_engine": "docling"})
    els, _, warnings = extract_pdf(SAMPLES / "expense_policy_2024.pdf", s)
    assert any("docling" in w for w in warnings)
    assert any(e.type == "table" for e in els)       # fast reader still found the tables
