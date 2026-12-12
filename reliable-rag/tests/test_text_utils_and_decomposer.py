import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag.llm import LLMClient
from verify.claim_decomposer import ClaimDecomposer
from verify.text_utils import extract_numbers, strip_reference_markers


class FakeLLM(LLMClient):
    """Fake LLM with a configured claim-decomposition response."""

    def __init__(self, response: str) -> None:
        """Initialize the fake response."""

        self.response = response
        self.calls = 0
        self.last_prompt = ""

    def generate(self, prompt: str, system: str | None = None) -> str:
        """Return the configured response and record the prompt."""

        self.calls += 1
        self.last_prompt = prompt
        return self.response


def test_section_reference_is_removed_and_bad_claim_is_dropped() -> None:
    """A fake model must not turn a section reference into a claim."""

    llm = FakeLLM(
        '{"claims":[{"text":"Work submitted within 24 hours receives a penalty of 10% of available marks.","source_sentence":"Work submitted within 24 hours receives a penalty of 10% of available marks."},{"text":"The penalty is 7.3.","source_sentence":"Section 7.3."}]}'
    )
    result = ClaimDecomposer(llm).decompose(
        "Work submitted within 24 hours receives a penalty of 10% "
        "of available marks (Section 7.3)."
    )

    assert len(result.claims) == 1
    assert result.claims[0].claim_id == "C001"
    assert "7.3" not in result.claims[0].text
    assert any("number 7.3" in warning for warning in result.warnings)
    assert result.ignored_references == ["(Section 7.3)"]
    assert "Section 7.3" not in llm.last_prompt


def test_reference_markers_are_removed_and_real_numbers_remain() -> None:
    """Reference markers disappear without removing factual numbers."""

    text = (
        "According to Section 7.3, 10% of work in 24 hours uses "
        "version 7.3 of the software (p. 5) [2] (1, 3, and 4)"
    )
    cleaned, removed = strip_reference_markers(text)

    assert "10%" in cleaned
    assert "24 hours" in cleaned
    assert "version 7.3 of the software" in cleaned
    assert "(p. 5)" in removed
    assert "[2]" in removed
    assert "(1, 3, and 4)" in removed
    assert "According to Section 7.3," in removed


def test_reference_only_claim_is_dropped() -> None:
    """A claim containing only a reference number is dropped."""

    llm = FakeLLM(
        '{"claims":[{"text":"Section 7.3.","source_sentence":"Section 7.3."}]}'
    )
    result = ClaimDecomposer(llm).decompose(
        "(Section 7.3)"
    )

    assert result.claims == []
    assert result.warnings


def test_claim_ids_stay_sequential_after_drop() -> None:
    """Remaining claim IDs should be renumbered after a dropped claim."""

    llm = FakeLLM(
        '{"claims":[{"text":"The penalty is 7.3.","source_sentence":"The penalty is 7.3."},{"text":"Work within 24 hours has a 10% penalty.","source_sentence":"Work within 24 hours has a 10% penalty."}]}'
    )
    result = ClaimDecomposer(llm).decompose(
        "Work within 24 hours has a 10% penalty (Section 7.3)."
    )

    assert [claim.claim_id for claim in result.claims] == ["C001"]
    assert result.claims[0].text == "Work within 24 hours has a 10% penalty."


def test_cleaning_without_references_is_unchanged() -> None:
    """Text without references should pass through unchanged."""

    text = "Students maintain 75% attendance."
    cleaned, removed = strip_reference_markers(text)

    assert cleaned == text
    assert removed == []


def test_extract_numbers_preserves_tokens() -> None:
    """Numeric extraction should include percent and decimal tokens."""

    assert extract_numbers("24 hours, 10%, 2023, and version 7.3") == {
        "24",
        "10%",
        "2023",
        "7.3",
    }
