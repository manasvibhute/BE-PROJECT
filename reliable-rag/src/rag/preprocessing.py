import logging
import re
import unicodedata

from .schemas import PageRecord


logger = logging.getLogger(__name__)

_HYPHENATED_BREAK_RE = re.compile(r"(?<=\w)-[ \t]*\n[ \t]*(?=\w)")
_PAGE_NUMBER_LINE_RE = re.compile(r"^[\t ]*(?:[-–—]?[ \t]*\d+[ \t]*[-–—]?)[\t ]*$")
_REPEATED_BLANK_LINES_RE = re.compile(r"\n[ \t]*\n(?:[ \t]*\n)+")


def clean_page_text(text: str) -> str:
    """Clean extracted PDF text while preserving important numeric content.

    Args:
        text: Raw text extracted from one PDF page.

    Returns:
        Normalized text with line artifacts removed.
    """

    normalized = unicodedata.normalize("NFKC", text).replace("\x00", "")
    normalized = _HYPHENATED_BREAK_RE.sub("", normalized)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")

    lines = [
        line
        for line in normalized.splitlines()
        if not _PAGE_NUMBER_LINE_RE.fullmatch(line)
    ]
    normalized = "\n".join(lines)
    normalized = re.sub(r"[^\S\n]+", " ", normalized)
    normalized = re.sub(r" *\n *", "\n", normalized)
    normalized = _REPEATED_BLANK_LINES_RE.sub("\n\n", normalized)
    return normalized.strip()


def clean_page(page: PageRecord) -> PageRecord | None:
    """Clean one page and drop it if no content remains.

    Args:
        page: Raw page record.

    Returns:
        A cleaned page record with raw_text replaced, or None when empty.
    """

    cleaned_text = clean_page_text(page.raw_text)
    if not cleaned_text:
        logger.warning(
            "Dropping page %d in %s after cleaning",
            page.page_number,
            page.doc_name,
        )
        return None
    return PageRecord(
        doc_name=page.doc_name,
        page_number=page.page_number,
        raw_text=cleaned_text,
    )


def clean_pages(pages: list[PageRecord]) -> list[PageRecord]:
    """Clean a list of pages and remove pages emptied by cleaning.

    Args:
        pages: Raw page records.

    Returns:
        Cleaned non-empty page records.
    """

    cleaned_pages: list[PageRecord] = []
    for page in pages:
        cleaned = clean_page(page)
        if cleaned is not None:
            cleaned_pages.append(cleaned)
    return cleaned_pages