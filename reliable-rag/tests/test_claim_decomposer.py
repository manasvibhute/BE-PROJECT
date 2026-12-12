import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag.llm import LLMClient, OllamaClient
from verify.claim_decomposer import ClaimDecomposer


class FakeLLMClient(LLMClient):
    """Fake LLM client for deterministic claim-decomposition tests."""

    def __init__(self, response: str = "", error: Exception | None = None) -> None:
        """Initialize the fake response or error."""

        self.response = response
        self.error = error
        self.calls = 0

    def generate(self, prompt: str, system: str | None = None) -> str:
        """Return the configured response or raise the configured error."""

        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.response


def test_compound_sentence_becomes_two_claims() -> None:
    """Compound input should produce two atomic claims."""

    llm = FakeLLMClient(
        '{"claims":[{"text":"The course requires 75% attendance.","source_sentence":"The course requires 75% attendance and allows one resubmission."},{"text":"The course allows one resubmission.","source_sentence":"The course requires 75% attendance and allows one resubmission."}]}'
    )
    result = ClaimDecomposer(llm).decompose(
        "The course requires 75% attendance and allows one resubmission."
    )

    assert result.method == "llm"
    assert [claim.text for claim in result.claims] == [
        "The course requires 75% attendance.",
        "The course allows one resubmission.",
    ]


def test_numbers_and_percentages_are_preserved() -> None:
    """Numbers and percentages must remain unchanged in claim text."""

    llm = FakeLLMClient(
        '{"claims":[{"text":"Students must maintain 75% attendance.","source_sentence":"Students must maintain 75% attendance."},{"text":"Students below 65% can receive automatic relaxation.","source_sentence":"Students below 65% can receive automatic relaxation."}]}'
    )
    result = ClaimDecomposer(llm).decompose(
        "Students must maintain 75% attendance. "
        "Students below 65% can receive automatic relaxation."
    )

    assert "75%" in result.claims[0].text
    assert "65%" in result.claims[1].text


def test_malformed_json_triggers_fallback() -> None:
    """Malformed model JSON should produce sentence-based fallback claims."""

    llm = FakeLLMClient("not valid json")
    result = ClaimDecomposer(llm).decompose(
        "Students must maintain 75% attendance. "
        "Students below 65% can receive automatic relaxation."
    )

    assert result.method == "fallback"
    assert len(result.claims) == 2
    assert result.warnings


def test_markdown_fenced_json_is_parsed() -> None:
    """Markdown-fenced JSON should be cleaned and parsed."""

    llm = FakeLLMClient(
        '```json\n{"claims":[{"text":"Alice joined in 2022.","source_sentence":"Alice joined in 2022."}]}\n```'
    )
    result = ClaimDecomposer(llm).decompose("Alice joined in 2022.")

    assert result.method == "llm"
    assert result.claims[0].text == "Alice joined in 2022."


@pytest.mark.parametrize(
    "answer",
    ["", "I could not find this in the provided documents."],
)
def test_empty_or_not_found_answer_skips_llm(answer: str) -> None:
    """Empty and not-found answers should not call the LLM."""

    llm = FakeLLMClient("this should not be returned")
    result = ClaimDecomposer(llm).decompose(answer)

    assert result.claims == []
    assert llm.calls == 0


def test_claim_ids_are_sequential() -> None:
    """Claim IDs should be deterministic and sequential."""

    llm = FakeLLMClient(
        '{"claims":[{"text":"First fact.","source_sentence":"First fact."},{"text":"Second fact.","source_sentence":"Second fact."}]}'
    )
    result = ClaimDecomposer(llm).decompose("First fact. Second fact.")

    assert [claim.claim_id for claim in result.claims] == ["C001", "C002"]


def test_duplicate_claims_are_removed() -> None:
    """Duplicate claim text should be removed."""

    llm = FakeLLMClient(
        '{"claims":[{"text":"The value is 10.","source_sentence":"The value is 10."},{"text":" The value is 10. ","source_sentence":"The value is 10."}]}'
    )
    result = ClaimDecomposer(llm).decompose("The value is 10.")

    assert len(result.claims) == 1
    assert result.claims[0].claim_id == "C001"


def test_llm_error_uses_fallback() -> None:
    """An LLM exception should use fallback sentence splitting."""

    llm = FakeLLMClient(error=RuntimeError("model unavailable"))
    result = ClaimDecomposer(llm).decompose(
        "First fact. Second fact."
    )

    assert result.method == "fallback"
    assert len(result.claims) == 2
    assert result.warnings


@pytest.mark.slow
def test_real_model_decomposition() -> None:
    """Optional real-model test for a local Ollama instance."""

    llm = OllamaClient()
    result = ClaimDecomposer(llm).decompose(
        "Students must maintain 75% attendance. "
        "Students below 65% can receive automatic relaxation."
    )

    assert len(result.claims) >= 2