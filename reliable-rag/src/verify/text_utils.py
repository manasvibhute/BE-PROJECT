import re
from typing import Iterable


_NUMBER_RE = re.compile(
    r"(?<![\w.])\d+(?:\.\d+)?%?(?!\w)"
)

_PAREN_REFERENCE_RE = re.compile(
    r"\(\s*(?:"
    r"Section\s+\d+(?:\.\d+(?:\.\d+)*)?"
    r"|Sec\.\s*\d+(?:\.\d+(?:\.\d+)*)?"
    r"|Clause\s+\d+(?:\.\d+(?:\.\d+)*)?"
    r"|p\.\s*\d+(?:-\d+)?"
    r"|pp\.\s*\d+(?:-\d+)?(?:\s*[,;/]\s*\d+(?:-\d+)*)?"
    r"|Page\s+\d+(?:-\d+)?"
    r"|Passage\s+\d+(?:\s*[,;/]\s*\d+)*"
    r"|(?:and\s+)?\d+(?:\s*[,;/]\s*(?:and\s+)?\d+)*"
    r")\s*\)",
    flags=re.IGNORECASE,
)

_BRACKET_REFERENCE_RE = re.compile(
    r"\[\s*\d+(?:\s*[,;/]\s*\d+)*\s*\]",
)

_LEAD_REFERENCE_RE = re.compile(
    r"\b(?:According\s+to|As\s+per|Under)\s+"
    r"(?:Section|Sec\.|Clause|Page|p\.|pp\.)\s*\d+(?:\.\d+(?:\.\d+)*)?(?:-\d+)?[,:]?\s*",
    flags=re.IGNORECASE,
)

_TRAILING_REFERENCE_RE = re.compile(
    r",?\s+(?:as\s+stated\s+in)\s+"
    r"(?:Section|Sec\.|Clause|Page|p\.|pp\.)\s*\d+(?:\.\d+(?:\.\d+)*)?(?:-\d+)?\.?",
    flags=re.IGNORECASE,
)


def strip_reference_markers(text: str) -> tuple[str, list[str]]:
    """Remove source-reference markers while preserving factual numbers."""

    cleaned = text or ""
    removed: list[str] = []

    for pattern in (
        _PAREN_REFERENCE_RE,
        _BRACKET_REFERENCE_RE,
        _LEAD_REFERENCE_RE,
        _TRAILING_REFERENCE_RE,
    ):
        matches = list(pattern.finditer(cleaned))
        for match in matches:
            exact = match.group(0).strip()
            if exact and exact not in removed:
                removed.append(exact)
        cleaned = pattern.sub(" ", cleaned)

    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = re.sub(r"\s+([,!?;:])", r"\1", cleaned)
    cleaned = re.sub(r"([(\[{])\s+", r"\1", cleaned)
    cleaned = re.sub(r"\s+([)\]}])", r"\1", cleaned)
    cleaned = re.sub(r"^([,;:.])\s*", "", cleaned)
    cleaned = re.sub(r"\s+([,;:.])\s*$", lambda match: match.group(1), cleaned)
    cleaned = cleaned.strip()
    return cleaned, removed


def extract_numbers(text: str) -> set[str]:
    """Extract numeric tokens, including decimal points and percent signs."""

    return set(match.group(0) for match in _NUMBER_RE.finditer(text or ""))
