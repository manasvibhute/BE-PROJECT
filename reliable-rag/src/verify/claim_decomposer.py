import json
import logging
import re
from typing import Any

from rag.llm import LLMClient

from .schemas import Claim, DecompositionResult
from .config import EvidenceSettings
from .text_utils import extract_numbers, strip_reference_markers


logger = logging.getLogger(__name__)

NOT_FOUND_ANSWER = "I could not find this in the provided documents."

DECOMPOSITION_PROMPT = """Split the answer into atomic, self-contained factual claims.

Rules:
- Output JSON only.
- Return an object with a "claims" array.
- Each claim must contain "text" and "source_sentence".
- Each claim states ONE fact.
- Keep every number, date, name, percentage, and condition exactly as written.
- Replace pronouns with the person or thing they refer to.
- Skip greetings, opinions, disclaimers, and non-factual text.
- Section, clause, page and passage numbers are references, not facts.
- Never create a claim whose only content is a reference number.
- Do not split a sentence into separate claims when one part is the condition,
  purpose, reason or consequence of the other. Keep conditions such as
  "to be eligible", "if", "unless", "provided that", "so that" and "because"
  attached to the fact they qualify.
- Never output a claim that states only a condition or consequence as an
  obligation. Do not output claims that say the same thing.
- Keep exception and qualifier clauses (unless, except, subject to,
  provided that, if) attached to the claim they qualify; never drop them.
- Keep conditional sentences containing where, when, whenever, if, unless,
  except, only if, only where, provided that, as long as, so that,
  in order to, to be eligible, because, subject to, although, while as
  one claim. Do not peel a condition off as a separate standalone fact.
- If the answer contains no factual claims, return {{"claims": []}}.

Example 1:
Answer: "The course requires 75% attendance and allows one resubmission."
Output: {{"claims":[{{"text":"The course requires 75% attendance.","source_sentence":"The course requires 75% attendance and allows one resubmission."}},{{"text":"The course allows one resubmission.","source_sentence":"The course requires 75% attendance and allows one resubmission."}}]}}

Example 2:
Answer: "Dr. Rao joined the department in 2022. She leads the robotics lab."
Output: {{"claims":[{{"text":"Dr. Rao joined the department in 2022.","source_sentence":"Dr. Rao joined the department in 2022."}},{{"text":"Dr. Rao leads the robotics lab.","source_sentence":"She leads the robotics lab."}}]}}

Example 3:
Answer: "Work submitted within 24 hours receives a penalty of 10% of available marks (Section 4.1)."
Output: {{"claims":[{{"text":"Work submitted within 24 hours receives a penalty of 10% of available marks.","source_sentence":"Work submitted within 24 hours receives a penalty of 10% of available marks."}}]}}

Example 4:
Answer: "A student must attend at least 75 percent of eligible instructional sessions in each course to be eligible for the regular end-semester examination in that course."
Output: {{"claims":[{{"text":"A student must attend at least 75 percent of eligible instructional sessions in each course to be eligible for the regular end-semester examination in that course.","source_sentence":"A student must attend at least 75 percent of eligible instructional sessions in each course to be eligible for the regular end-semester examination in that course."}}]}}

Example 5:
Answer: "Attendance is calculated separately for every course and projects are submitted every Friday."
Output: {{"claims":[{{"text":"Attendance is calculated separately for every course.","source_sentence":"Attendance is calculated separately for every course."}},{{"text":"Projects are submitted every Friday.","source_sentence":"Projects are submitted every Friday."}}]}}

Example 6:
Answer: "A student with attendance below 70 percent always makes a student eligible for the exception where documented exceptional circumstances exist and attendance is at least 65 percent."
Output: {{"claims":[{{"text":"A student with attendance below 70 percent always makes a student eligible for the exception where documented exceptional circumstances exist and attendance is at least 65 percent.","source_sentence":"A student with attendance below 70 percent always makes a student eligible for the exception where documented exceptional circumstances exist and attendance is at least 65 percent."}}]}}

Answer:
{answer}

JSON:"""


def _content_words(text: str) -> set[str]:
    """Extract lowercased non-stopword content words."""

    stopwords = {
        "a", "an", "and", "at", "by", "for", "from", "in", "of",
        "on", "or", "the", "to", "with", "is", "are", "was", "were",
        "that", "this", "it", "its", "each",
    }
    return {
        word
        for word in re.findall(r"[A-Za-z0-9]+(?:[.%][A-Za-z0-9]+)*", text.lower())
        if word not in stopwords
    }


def _is_condition_or_consequence_fragment(text: str) -> bool:
    """Detect standalone condition/consequence fragments from split sentences."""

    lowered = text.strip().lower()
    return lowered.startswith(
        (
            "to be ",
            "in order to ",
            "so that ",
            "provided that ",
            "unless ",
            "if ",
            "because ",
        )
    )


CONDITIONAL_MARKERS = (
    "where",
    "when",
    "whenever",
    "if",
    "unless",
    "except",
    "only if",
    "only where",
    "provided that",
    "as long as",
    "so that",
    "in order to",
    "to be eligible",
    "because",
    "subject to",
    "although",
    "while",
)


def _contains_conditional_marker(text: str) -> bool:
    """Return whether a cleaned source sentence contains a whole conditional marker."""

    lowered = f" {text.lower()} "
    return any(
        re.search(rf"\b{re.escape(marker)}\b", lowered)
        for marker in CONDITIONAL_MARKERS
    )


def _claims_are_near_duplicate(
    left: str,
    right: str,
    threshold: float,
) -> bool:
    """Return whether two claims are content-subset or high-overlap duplicates."""

    left_words = _content_words(left)
    right_words = _content_words(right)
    if not left_words or not right_words:
        return False
    if left_words.issubset(right_words) or right_words.issubset(left_words):
        return True
    intersection = left_words & right_words
    smaller = min(len(left_words), len(right_words))
    return smaller > 0 and len(intersection) / smaller >= threshold


def _is_reference_only(text: str) -> bool:
    """Return whether text contains no factual words beyond reference labels."""

    without_numbers = re.sub(r"\d+(?:\.\d+)?%?", " ", text)
    words = re.findall(r"[A-Za-z]+", without_numbers)
    reference_words = {
        "section",
        "sec",
        "clause",
        "page",
        "pages",
        "passage",
        "pp",
        "p",
    }
    return bool(words) is False or all(
        word.lower() in reference_words for word in words
    )


class ClaimDecomposer:
    """Split generated answers into atomic factual claims."""

    def __init__(self, llm_client: LLMClient) -> None:
        """Initialize the decomposer with an existing LLM client."""

        self.llm_client = llm_client

    def decompose(self, answer: str) -> DecompositionResult:
        """Decompose an answer, falling back to sentence splitting on failure."""

        normalized_answer = answer.strip()
        if not normalized_answer or normalized_answer == NOT_FOUND_ANSWER:
            return DecompositionResult(
                original_answer=answer,
                claims=[],
                method="llm",
                warnings=[],
                ignored_references=[],
            )

        cleaned_answer, ignored_references = strip_reference_markers(
            normalized_answer
        )
        if not cleaned_answer:
            return DecompositionResult(
                original_answer=answer,
                claims=[],
                method="llm",
                warnings=[
                    "Dropped claim: answer contains only source references"
                ],
                ignored_references=ignored_references,
            )

        try:
            response = self.llm_client.generate(
                DECOMPOSITION_PROMPT.format(answer=cleaned_answer)
            )
            claim_items = self._parse_claim_items(response)
        except Exception as error:
            warning = f"Claim decomposition LLM failed; used fallback: {error}"
            logger.warning(warning)
            return self._fallback(
                cleaned_answer,
                answer,
                warning,
                ignored_references,
            )

        claims: list[Claim] = []
        seen: set[str] = set()
        warnings: list[str] = []
        cleaned_numbers = extract_numbers(cleaned_answer)
        for item in claim_items:
            text = str(item.get("text", "")).strip()
            raw_source_sentence = str(
                item.get("source_sentence", "") or cleaned_answer
            ).strip()
            source_sentence, _removed_source_references = strip_reference_markers(
                raw_source_sentence
            )
            if not text:
                continue
            marker_match = re.match(
                r"^\s*(Unless|Except|Subject to|Provided that|If)\b",
                source_sentence,
                re.IGNORECASE,
            )
            if marker_match:
                marker_word = marker_match.group(1).lower()
                if not re.match(
                    rf"^\s*{re.escape(marker_word)}\b",
                    text,
                    re.IGNORECASE,
                ):
                    text = source_sentence
                    warning = f"Restored qualifier for C{len(claims) + 1:03d}"
                    warnings.append(warning)
                    logger.warning(warning)
            if _is_condition_or_consequence_fragment(text) and not marker_match:
                claim_id = f"C{len(claims) + 1:03d}"
                warning = (
                    f"Dropped claim {claim_id}: standalone condition or "
                    "consequence fragment"
                )
                warnings.append(warning)
                logger.warning(warning)
                continue
            if len(text.split()) < 3 and _is_reference_only(text):
                claim_id = f"C{len(claims) + 1:03d}"
                warning = (
                    f"Dropped claim {claim_id}: claim is shorter than 3 words "
                    "and contains only a reference"
                )
                warnings.append(warning)
                logger.warning(warning)
                continue

            missing_numbers = extract_numbers(text) - cleaned_numbers
            if missing_numbers:
                claim_id = f"C{len(claims) + 1:03d}"
                for number in sorted(missing_numbers):
                    warning = (
                        f"Dropped claim {claim_id}: number {number} "
                        "not found in cleaned answer"
                    )
                    warnings.append(warning)
                    logger.warning(warning)
                continue

            duplicate_key = re.sub(r"\s+", " ", text).strip().lower()
            if duplicate_key in seen:
                continue
            seen.add(duplicate_key)

            threshold = EvidenceSettings().claim_dedup_overlap
            near_duplicate_index: int | None = None
            for index, existing in enumerate(claims):
                if _claims_are_near_duplicate(
                    existing.text,
                    text,
                    threshold,
                ):
                    near_duplicate_index = index
                    break

            if near_duplicate_index is not None:
                existing = claims[near_duplicate_index]
                if len(text) > len(existing.text):
                    warning = (
                        f"Dropped near-duplicate claim C{near_duplicate_index + 1:03d}: "
                        "kept the more specific claim"
                    )
                    warnings.append(warning)
                    logger.warning(warning)
                    claims[near_duplicate_index] = Claim(
                        claim_id=f"C{near_duplicate_index + 1:03d}",
                        text=text,
                        source_sentence=source_sentence or cleaned_answer,
                    )
                else:
                    warning = (
                        f"Dropped near-duplicate claim "
                        f"C{len(claims) + 1:03d}: kept the more specific claim"
                    )
                    warnings.append(warning)
                    logger.warning(warning)
                continue

            claims.append(
                Claim(
                    claim_id=f"C{len(claims) + 1:03d}",
                    text=text,
                    source_sentence=source_sentence or cleaned_answer,
                )
            )

        claims = [
            claim.model_copy(update={"claim_id": f"C{index:03d}"})
            for index, claim in enumerate(claims, start=1)
        ]

        settings = EvidenceSettings()
        if settings.decomposer_collapse_conditionals:
            sentence_claim_counts: dict[str, int] = {}
            for claim in claims:
                source_key = re.sub(
                    r"\s+",
                    " ",
                    claim.source_sentence.strip().lower(),
                )
                sentence_claim_counts[source_key] = (
                    sentence_claim_counts.get(source_key, 0) + 1
                )

            collapsed: list[Claim] = []
            collapsed_sources: set[str] = set()
            for claim in claims:
                source_cleaned = re.sub(
                    r"\s+",
                    " ",
                    claim.source_sentence.strip(),
                )
                source_key = source_cleaned.lower()
                if (
                    _contains_conditional_marker(source_cleaned)
                    and source_key not in collapsed_sources
                ):
                    original_count = sentence_claim_counts.get(
                        source_key,
                        1,
                    )
                    if original_count > 1:
                        warning = (
                            "Kept sentence as one claim to preserve its "
                            f"condition (was {original_count} claims)"
                        )
                        warnings.append(warning)
                        logger.warning(warning)
                    collapsed.append(
                        Claim(
                            claim_id=f"C{len(collapsed) + 1:03d}",
                            text=source_cleaned,
                            source_sentence=source_cleaned,
                        )
                    )
                    collapsed_sources.add(source_key)
                elif source_key not in collapsed_sources:
                    collapsed.append(
                        claim.model_copy(
                            update={"claim_id": f"C{len(collapsed) + 1:03d}"}
                        )
                    )
                    collapsed_sources.add(source_key)

            claims = collapsed

        if not claims:
            warning = "Claim decomposition produced no valid claims; used fallback."
            logger.warning(warning)
            warnings.append(warning)
            return self._fallback(
                cleaned_answer,
                answer,
                warning,
                ignored_references,
                warnings,
            )

        return DecompositionResult(
            original_answer=answer,
            claims=claims,
            method="llm",
            warnings=warnings,
            ignored_references=ignored_references,
        )

    def _parse_claim_items(self, response: str) -> list[dict[str, Any]]:
        """Parse, clean, and validate claim JSON from model output."""

        cleaned = response.strip()
        cleaned = re.sub(
            r"^\s*```(?:json)?\s*", "",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(r"\s*```\s*$", "", cleaned)

        candidates: list[str] = [cleaned]
        object_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        array_match = re.search(r"\[.*\]", cleaned, flags=re.DOTALL)
        if object_match:
            candidates.append(object_match.group(0))
        if array_match:
            candidates.append(array_match.group(0))

        for candidate in candidates:
            try:
                parsed = json.loads(candidate)
            except json.JSONDecodeError:
                continue

            if isinstance(parsed, dict):
                items = parsed.get("claims")
            elif isinstance(parsed, list):
                items = parsed
            else:
                items = None

            if not isinstance(items, list):
                continue

            valid_items: list[dict[str, Any]] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                text = item.get("text")
                if not isinstance(text, str) or not text.strip():
                    continue
                source_sentence = item.get("source_sentence")
                valid_items.append(
                    {
                        "text": text,
                        "source_sentence": (
                            source_sentence
                            if isinstance(source_sentence, str)
                            else ""
                        ),
                    }
                )
            return valid_items

        raise ValueError("LLM output did not contain valid claim JSON")

    def _fallback(
        self,
        normalized_answer: str,
        original_answer: str,
        warning: str,
        ignored_references: list[str],
        existing_warnings: list[str] | None = None,
    ) -> DecompositionResult:
        """Split answer text into sentence-based claims."""

        sentences = [
            sentence.strip()
            for sentence in re.split(
                r"(?<=[.!?])\s+(?=[A-Z0-9])|\n+",
                normalized_answer,
            )
            if sentence.strip()
        ]
        claims: list[Claim] = []
        seen: set[str] = set()
        warnings = list(existing_warnings or [])
        warnings.append(warning)
        cleaned_numbers = extract_numbers(normalized_answer)
        for sentence in sentences:
            if _is_condition_or_consequence_fragment(sentence):
                claim_id = f"C{len(claims) + 1:03d}"
                drop_warning = (
                    f"Dropped claim {claim_id}: standalone condition or "
                    "consequence fragment"
                )
                warnings.append(drop_warning)
                logger.warning(drop_warning)
                continue
            if len(sentence.split()) < 3 and _is_reference_only(sentence):
                claim_id = f"C{len(claims) + 1:03d}"
                drop_warning = (
                    f"Dropped claim {claim_id}: claim is shorter than 3 words "
                    "and contains only a reference"
                )
                warnings.append(drop_warning)
                logger.warning(drop_warning)
                continue
            missing_numbers = extract_numbers(sentence) - cleaned_numbers
            if missing_numbers:
                claim_id = f"C{len(claims) + 1:03d}"
                for number in sorted(missing_numbers):
                    drop_warning = (
                        f"Dropped claim {claim_id}: number {number} "
                        "not found in cleaned answer"
                    )
                    warnings.append(drop_warning)
                    logger.warning(drop_warning)
                continue
            duplicate_key = re.sub(r"\s+", " ", sentence).strip().lower()
            if duplicate_key in seen:
                continue
            seen.add(duplicate_key)

            threshold = EvidenceSettings().claim_dedup_overlap
            near_duplicate_index: int | None = None
            for index, existing in enumerate(claims):
                if _claims_are_near_duplicate(
                    existing.text,
                    sentence,
                    threshold,
                ):
                    near_duplicate_index = index
                    break
            if near_duplicate_index is not None:
                existing = claims[near_duplicate_index]
                if len(sentence) > len(existing.text):
                    claims[near_duplicate_index] = Claim(
                        claim_id=f"C{near_duplicate_index + 1:03d}",
                        text=sentence,
                        source_sentence=sentence,
                    )
                drop_warning = (
                    f"Dropped near-duplicate claim "
                    f"C{len(claims) + 1:03d}: kept the more specific claim"
                )
                warnings.append(drop_warning)
                logger.warning(drop_warning)
                continue

            claims.append(
                Claim(
                    claim_id=f"C{len(claims) + 1:03d}",
                    text=sentence,
                    source_sentence=sentence,
                )
            )

        claims = [
            claim.model_copy(update={"claim_id": f"C{index:03d}"})
            for index, claim in enumerate(claims, start=1)
        ]

        return DecompositionResult(
            original_answer=original_answer,
            claims=claims,
            method="fallback",
            warnings=warnings,
            ignored_references=ignored_references,
        )