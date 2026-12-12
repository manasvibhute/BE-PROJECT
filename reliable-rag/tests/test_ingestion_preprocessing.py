import sys
from pathlib import Path

import fitz


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag.ingestion import load_pdf, load_pdfs
from rag.preprocessing import clean_page, clean_page_text


def test_load_pdf_preserves_pages_and_skips_empty_page(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    document = fitz.open()
    document.new_page()
    document[0].insert_text((72, 72), "Accuracy is 75%")
    document.new_page()
    document.new_page()
    document[2].insert_text((72, 72), "Page 24\nRevenue on 2026-12-11.")
    document.save(pdf_path)
    document.close()

    pages = load_pdf(pdf_path)

    assert [page.page_number for page in pages] == [1, 3]
    assert [page.doc_name for page in pages] == ["sample.pdf", "sample.pdf"]
    assert "75%" in pages[0].raw_text
    assert "Page 24" in pages[1].raw_text


def test_load_pdfs_handles_missing_and_corrupt_files(tmp_path: Path) -> None:
    corrupt_path = tmp_path / "corrupt.pdf"
    corrupt_path.write_bytes(b"this is not a pdf")

    assert load_pdfs(tmp_path) == []
    assert load_pdf(tmp_path / "missing.pdf") == []


def test_cleaning_preserves_numbers_percentages_dates_and_page_label() -> None:
    raw_text = (
        "The accu-\n"
        "racy is 75% on 2026-12-11.\n"
        "\n"
        "Page 24\n"
        "\x00\n"
        "See section 3."
    )

    cleaned = clean_page_text(raw_text)

    assert "accuracy" in cleaned
    assert "75%" in cleaned
    assert "2026-12-11" in cleaned
    assert "Page 24" in cleaned
    assert "3" in cleaned
    assert "\x00" not in cleaned


def test_clean_page_drops_empty_result() -> None:
    from rag.schemas import PageRecord

    page = PageRecord(doc_name="blank.pdf", page_number=2, raw_text="24")

    assert clean_page(page) is None
