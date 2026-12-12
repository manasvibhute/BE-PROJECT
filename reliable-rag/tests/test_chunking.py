import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag.chunking import chunk_pages
from rag.schemas import PageRecord


def test_overlap_metadata_and_chunk_size() -> None:
    page = PageRecord(
        doc_name="sample.pdf",
        page_number=2,
        raw_text=(
            "A sentence with enough text to require more than one chunk. "
            "Another sentence continues the document with useful details. "
            "Final sentence closes the page."
        ),
    )

    chunks = chunk_pages([page], chunk_size=80, chunk_overlap=20)

    assert len(chunks) > 1
    assert all(chunk.doc_name == "sample.pdf" for chunk in chunks)
    assert all(chunk.page_number == 2 for chunk in chunks)
    assert all(len(chunk.text) <= 100 for chunk in chunks)

    for left, right in zip(chunks, chunks[1:]):
        if left.text and right.text:
            assert len(set(left.text[-20:].split()) & set(right.text[:20].split())) >= 1


def test_numeric_content_is_not_split_and_ids_are_stable() -> None:
    page = PageRecord(
        doc_name="numbers.pdf",
        page_number=1,
        raw_text=("The measured accuracy is 75.5% and should remain intact. " * 12),
    )

    first = chunk_pages([page], chunk_size=60, chunk_overlap=10)
    second = chunk_pages([page], chunk_size=60, chunk_overlap=10)

    assert all("75.5" not in chunk.text or "75.5%" in chunk.text for chunk in first)
    assert all(
        left.chunk_id == right.chunk_id
        for left, right in zip(first, second)
    )
    assert [chunk.chunk_id for chunk in first] == [chunk.chunk_id for chunk in second]


def test_short_page_empty_input_and_document_boundary() -> None:
    short = PageRecord(doc_name="short.pdf", page_number=3, raw_text="Short page.")
    first = PageRecord(doc_name="first.pdf", page_number=1, raw_text="x" * 180)
    second = PageRecord(doc_name="second.pdf", page_number=1, raw_text="y" * 180)

    short_chunks = chunk_pages([short], chunk_size=500, chunk_overlap=100)
    assert len(short_chunks) == 1
    assert short_chunks[0].chunk_id == "short.pdf_p3_c1"
    assert chunk_pages([], chunk_size=500, chunk_overlap=100) == []

    mixed = chunk_pages([first, second], chunk_size=100, chunk_overlap=20)
    assert all(
        chunk.text.isdigit() or set(chunk.text) == {"x"}
        or set(chunk.text) == {"y"}
        for chunk in mixed
    )
    assert not any("x" in chunk.text and "y" in chunk.text for chunk in mixed)


def test_overlap_validation() -> None:
    page = PageRecord(doc_name="test.pdf", page_number=1, raw_text="text")

    try:
        chunk_pages([page], chunk_size=10, chunk_overlap=10)
    except ValueError as error:
        assert "smaller" in str(error)
    else:
        raise AssertionError("Expected overlapping configuration to be rejected")
