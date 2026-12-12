import logging
from pathlib import Path

import fitz

from .schemas import PageRecord


logger = logging.getLogger(__name__)


def load_pdf(file_path: str | Path) -> list[PageRecord]:
    """Load a PDF and return one raw record per non-empty page.

    Args:
        file_path: Path to the PDF file.

    Returns:
        Extracted page records. Empty pages are skipped.

    Raises:
        No exceptions are raised for missing, corrupt, or encrypted PDFs;
        such files are logged and return an empty list.
    """

    path = Path(file_path)
    if not path.is_file():
        logger.warning("PDF file does not exist: %s", path)
        return []

    document: fitz.Document | None = None
    try:
        document = fitz.open(path)
        if document.is_encrypted and document.needs_pass:
            logger.warning("Encrypted PDF cannot be loaded without a password: %s", path)
            return []

        records: list[PageRecord] = []
        for page_index in range(document.page_count):
            page_number = page_index + 1
            try:
                text = document.load_page(page_index).get_text("text")
            except Exception:
                logger.exception(
                    "Could not extract text from page %d of %s",
                    page_number,
                    path.name,
                )
                continue

            if not text or not text.strip():
                logger.warning(
                    "Skipping empty page %d in %s",
                    page_number,
                    path.name,
                )
                continue

            records.append(
                PageRecord(
                    doc_name=path.name,
                    page_number=page_number,
                    raw_text=text,
                )
            )

        return records
    except (fitz.FileDataError, RuntimeError):
        logger.exception("Could not open PDF as a valid document: %s", path)
        return []
    except Exception:
        logger.exception("Unexpected error while loading PDF: %s", path)
        return []
    finally:
        if document is not None:
            document.close()


def load_pdfs(folder_path: str | Path) -> list[PageRecord]:
    """Load every PDF in a folder.

    Args:
        folder_path: Folder containing PDF files.

    Returns:
        Raw page records from all valid PDFs.
    """

    folder = Path(folder_path)
    if not folder.is_dir():
        logger.warning("PDF folder does not exist or is not a directory: %s", folder)
        return []

    records: list[PageRecord] = []
    for pdf_path in sorted(folder.glob("*.pdf")):
        records.extend(load_pdf(pdf_path))
    return records


load_all_pdfs = load_pdfs