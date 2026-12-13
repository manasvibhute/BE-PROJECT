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


_ABBREVIATIONS = {"e.g.", "i.e.", "dr.", "no.", "mr.", "mrs.", "vs."}
_STOPWORDS = {
    "a", "an", "and", "at", "by", "for", "from", "in", "of", "on",
    "or", "the", "to", "with", "is", "are", "was", "were", "be",
    "been", "that", "this", "it", "its", "each",
}


def split_sentences(text: str) -> list[str]:
    """Split passage text into sentences without breaking decimals or references."""

    if not str(text or "").strip():
        return []

    raw = str(text).replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.strip() for line in raw.split("\n") if line.strip()]
    units: list[str] = []
    heading_re = re.compile(
        r"^(?:(?:\d+(?:\.\d+)*)|(?:[A-Z](?:\.\d+)?)|(?:Appendix\s+[A-Z]))\s+"
        r"[A-Z][A-Za-z -]{1,80}(?<!\.)$"
    )
    for line in lines:
        if heading_re.match(line) and len(re.findall(r"[A-Za-z]+", line)) <= 10:
            units.append(f"<HEADING>{line}")
        else:
            units.append(line)
    joined = " ".join(units)
    protected: list[str] = []

    def protect(match: re.Match[str]) -> str:
        protected.append(match.group(0))
        return f" __PROTECTED_{len(protected) - 1}__ "

    joined = re.sub(
        r"\b(?:\d+\.\d+%?|\b(?:Section|Sec\.|Clause|Page|pp?|Passage)\s+\d+(?:\.\d+)*)",
        protect,
        joined,
        flags=re.IGNORECASE,
    )
    for abbreviation in _ABBREVIATIONS:
        joined = re.sub(
            re.escape(abbreviation),
            protect,
            joined,
            flags=re.IGNORECASE,
        )

    sentences: list[str] = []
    start = 0
    for match in re.finditer(r"[.!?](?:[\"')\]]+)?(?=\s+[A-Z0-9])", joined):
        end = match.end()
        candidate = joined[start:end].strip()
        if candidate:
            sentences.append(candidate)
            start = end

    tail = joined[start:].strip()
    if tail:
        sentences.append(tail)

    cleaned: list[str] = []
    heading_re = re.compile(
        r"^\d+(?:\.\d+)*\s+[A-Z][A-Za-z -]{2,}\s+(?=[A-Z][a-z])"
    )
    for sentence in sentences:
        sentence = re.sub(r"\s+", " ", sentence).strip()
        for index, original in enumerate(protected):
            sentence = sentence.replace(f"__PROTECTED_{index}__", original)
        sentence = re.sub(r"\s+([,.!?;:])", r"\1", sentence)
        sentence = heading_re.sub("", sentence, count=1).strip()
        if sentence:
            cleaned.append(sentence)
    return cleaned


def build_premises(
    passage: str,
    claim: str,
    max_premises: int,
    window: int,
) -> list[str]:
    """Build and rank single-sentence or adjacent-sentence premise candidates."""

    if max_premises <= 0 or window <= 0:
        return []

    heading_re = re.compile(
        r"^(?:(?:\d+(?:\.\d+)*)|(?:[A-Z](?:\.\d+)?)|(?:Appendix\s+[A-Z]))\s+"
        r"[A-Z][A-Za-z -]{1,80}(?<!\.)$"
    )
    sections: list[str] = []
    current_lines: list[str] = []
    raw = str(passage or "").replace("\r", "\n")
    for line in raw.split("\n"):
        line = line.strip()
        if not line:
            continue
        if heading_re.match(line) and len(re.findall(r"[A-Za-z]+", line)) <= 10:
            if current_lines:
                sections.append(" ".join(current_lines))
                current_lines = []
        current_lines.append(line)
    if current_lines:
        sections.append(" ".join(current_lines))

    sentences: list[str] = []
    section_groups: list[list[str]] = []
    for section in sections:
        section_sentences = split_sentences(section)
        sentences.extend(section_sentences)
        section_groups.append(section_sentences)
    if not sentences:
        whole = re.sub(r"\s+", " ", str(passage or "")).strip()
        return [whole] if whole else []

    candidates: list[str] = []
    for group in section_groups:
        for size in range(1, min(window, len(group)) + 1):
            for start in range(0, len(group) - size + 1):
                candidate = " ".join(group[start:start + size]).strip()
                if candidate and candidate not in candidates:
                    candidates.append(candidate)

    claim_words = {
        word
        for word in re.findall(r"[A-Za-z0-9]+(?:[.%][A-Za-z0-9]+)*", claim.lower())
        if word not in _STOPWORDS
    }

    ranked: list[tuple[int, int, str]] = []
    for position, candidate in enumerate(candidates):
        candidate_words = {
            word
            for word in re.findall(r"[A-Za-z0-9]+(?:[.%][A-Za-z0-9]+)*", candidate.lower())
            if word not in _STOPWORDS
        }
        overlap = len(claim_words & candidate_words)
        ranked.append((-overlap, position, candidate))

    ranked.sort(key=lambda item: (item[0], item[1]))
    return [candidate for _overlap, _position, candidate in ranked[:max_premises]]
