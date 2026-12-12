import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag.llm import LLMClient
from verify.claim_decomposer import ClaimDecomposer


class FakeLLM(LLMClient):
    """Fake LLM with a configured JSON response."""

    def __init__(self, response: str) -> None:
        """Initialize the fake response."""

        self.response = response

    def generate(self, prompt: str, system: str | None = None) -> str:
        """Return the configured fake response."""

        return self.response


P2 = (
    "A student must attend at least 75 percent of eligible instructional "
    "sessions in each course to be eligible for the regular end-semester "
    "examination in that course."
)


def test_p2_three_claim_output_collapses_to_one() -> None:
    """Near-duplicate claims should collapse into the longer full claim."""

    full = P2
    shorter = (
        "A student must attend at least 75 percent of eligible "
        "instructional sessions."
    )
    consequence = (
        "A student must be eligible for the regular end-semester "
        "examination in that course."
    )
    llm = FakeLLM(
        '{"claims":[{"text":"%s","source_sentence":"%s"},'
        '{"text":"%s","source_sentence":"%s"},'
        '{"text":"%s","source_sentence":"%s"}]}'
        % (full, P2, shorter, P2, consequence, P2)
    )

    result = ClaimDecomposer(llm).decompose(P2)

    assert len(result.claims) == 1
    assert result.claims[0].claim_id == "C001"
    assert "eligible" in result.claims[0].text
    assert result.warnings


def test_p2_single_correct_claim_is_kept() -> None:
    """One correct P2 claim should remain unchanged."""

    llm = FakeLLM(
        '{"claims":[{"text":"%s","source_sentence":"%s"}]}'
        % (P2, P2)
    )
    result = ClaimDecomposer(llm).decompose(P2)

    assert [claim.text for claim in result.claims] == [P2]


def test_independent_facts_remain_split() -> None:
    """Truly independent facts joined by and should remain separate."""

    llm = FakeLLM(
        '{"claims":[{"text":"Attendance is calculated separately for every course.","source_sentence":"Attendance is calculated separately for every course."},{"text":"Projects are submitted every Friday.","source_sentence":"Projects are submitted every Friday."}]}'
    )
    result = ClaimDecomposer(llm).decompose(
        "Attendance is calculated separately for every course "
        "and projects are submitted every Friday."
    )

    assert len(result.claims) == 2
    assert [claim.claim_id for claim in result.claims] == ["C001", "C002"]


@pytest.mark.slow
def test_real_p2_decomposition_output() -> None:
    """Report the real model's P2 decomposition, without changing it."""

    from rag.llm import OllamaClient

    result = ClaimDecomposer(OllamaClient()).decompose(P2)

    print("P2 real claim count:", len(result.claims))
    for claim in result.claims:
        print(claim.claim_id, claim.text)
