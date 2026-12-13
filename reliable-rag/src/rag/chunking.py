import logging
import re
from collections import defaultdict

from .config import Settings
from .schemas import Chunk, PageRecord


logger = logging.getLogger(__name__)

_NUMERIC_TOKEN_RE = re.compile(
    r"(?<![\w])(?:[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:%|\b)|"
    r"[+-]?(?:\.\d+)(?:%|\b))"
)
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])(?:[ \t]+|\r?\n)")


def _numeric_spans(text: str) -> list[tuple[int, int]]:
    """Return character ranges occupied by complete numeric tokens."""

    return [(match.start(), match.end()) for match in _NUMERIC_TOKEN_RE.finditer(text)]


def _position_in_span(position: int, spans: list[tuple[int, int]]) -> tuple[int, int] | None:
    """Return the numeric span containing a character position, if any."""

    for start, end in spans:
        if start < position < end:
            return start, end
    return None


def _safe_window_end(text: str, start: int, proposed_end: int) -> int:
    """Avoid placing a chunk boundary inside a numeric token."""

    spans = _numeric_spans(text)
    containing = _position_in_span(proposed_end, spans)
    if containing is not None:
        span_start, span_end = containing
        if span_start <= start:
            return span_end
        safe_end = span_start
        if safe_end > start:
            return safe_end
    if proposed_end > start:
        return proposed_end
    return start + 1


def _sentence_boundary(text: str, start: int, proposed_end: int) -> int | None:
    """Find a sentence boundary near the proposed chunk end."""

    if proposed_end >= len(text):
        return proposed_end

    candidates = [
        match.end()
        for match in _SENTENCE_BOUNDARY_RE.finditer(text, start, proposed_end)
    ]
    if not candidates:
        return None

    return max(candidates)


def _word_boundary_before(text: str, proposed_end: int) -> int:
    """Return the nearest end boundary that does not end inside a word."""

    if proposed_end >= len(text):
        return len(text)
    if text[proposed_end].isspace():
        end = proposed_end
        while end < len(text) and text[end].isspace():
            end += 1
        return end
    end = proposed_end
    while end > 0 and not text[end - 1].isspace():
        end -= 1
    if end <= 0:
        return proposed_end
    while end > 0 and text[end - 1].isspace():
        end -= 1
    return end


def _word_boundary_after(text: str, position: int) -> int:
    """Return the nearest start boundary that does not begin inside a word."""

    if position <= 0:
        return 0
    if position >= len(text):
        return len(text)
    if text[position].isspace() or text[position - 1].isspace():
        start = position
        while start < len(text) and text[start].isspace():
            start += 1
        return start
    start = position
    while start > 0 and not text[start - 1].isspace():
        start -= 1
    return start


def chunk_page(
    page: PageRecord,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    """Split one cleaned page into character chunks.

    Args:
        page: Cleaned PDF page record.
        chunk_size: Maximum target characters per chunk.
        chunk_overlap: Characters repeated between adjacent chunks.

    Returns:
        Chunks belonging only to this page.

    Raises:
        ValueError: If chunk_size is not positive or overlap is invalid.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    text = page.raw_text.strip()
    if not text:
        logger.warning(
            "Skipping empty cleaned page %d in %s",
            page.page_number,
            page.doc_name,
        )
        return []

    chunks: list[Chunk] = []
    start = 0
    spans = _numeric_spans(text)
    chunk_index = 1

    while start < len(text):
        previous_start = start
        proposed_end = min(start + chunk_size, len(text))
        sentence_end = _sentence_boundary(text, start, proposed_end)
        end = proposed_end if sentence_end is None else sentence_end
        end = _safe_window_end(text, start, end)
        end = _word_boundary_before(text, end)
        end = min(end, len(text))

        if end <= start:
            end = min(start + 1, len(text))

        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append(
                Chunk(
                    doc_name=page.doc_name,
                    page_number=page.page_number,
                    chunk_id=f"{page.doc_name}_p{page.page_number}_c{chunk_index}",
                    text=chunk_text,
                )
            )
            chunk_index += 1

        if end >= len(text):
            break

        proposed_start = end - chunk_overlap
        start = _word_boundary_after(text, proposed_start)
        if start < 0:
            start = 0

        containing = _position_in_span(start, spans)
        if containing is not None:
            span_start, _ = containing
            start = span_start
        if start <= previous_start:
            start = previous_start + 1
        if start >= end:
            start = previous_start + 1

    return chunks


def chunk_pages(
    pages: list[PageRecord],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Chunk]:
    """Chunk cleaned pages without mixing documents or pages.

    Args:
        pages: Cleaned page records.
        chunk_size: Optional override for the configured chunk size.
        chunk_overlap: Optional override for the configured overlap.

    Returns:
        All chunks in input order.
    """

    settings = Settings()
    resolved_size = chunk_size if chunk_size is not None else settings.chunk_size
    resolved_overlap = (
        chunk_overlap if chunk_overlap is not None else settings.chunk_overlap
    )

    if resolved_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if resolved_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative")
    if resolved_overlap >= resolved_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks: list[Chunk] = []
    document_counts: dict[str, int] = defaultdict(int)

    for page in pages:
        page_chunks = chunk_page(page, resolved_size, resolved_overlap)
        chunks.extend(page_chunks)
        document_counts[page.doc_name] += len(page_chunks)

    for doc_name, count in document_counts.items():
        logger.info("Document %s produced %d chunks", doc_name, count)

    return chunks