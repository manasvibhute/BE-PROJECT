import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag.llm import LLMClient
from verify.claim_decomposer import ClaimDecomposer


class FakeLLM(LLMClient):
    def __init__(self, claims):
        self.claims = claims

    def generate(self, prompt: str, system: str | None = None) -> str:
        import json
        return json.dumps({"claims": self.claims})


def test_penalty_qualifier_is_restored() -> None:
    """Dropping an Unless qualifier must restore the full source sentence."""

    sentence = (
        "Unless a course outline states a stricter rule, work submitted "
        "within 24 hours after the deadline receives a penalty of "
        "10 percent of the available marks"
    )
    llm = FakeLLM([
        {
            "text": "Work submitted within 24 hours after the deadline receives a penalty of 10 percent.",
            "source_sentence": sentence,
        }
    ])
    result = ClaimDecomposer(llm).decompose(sentence)

    assert len(result.claims) == 1
    assert "Unless" in result.claims[0].text
    assert any("Restored qualifier" in warning for warning in result.warnings)


def test_sentence_without_qualifier_is_not_altered() -> None:
    """Ordinary claims should remain unchanged."""

    llm = FakeLLM([
        {
            "text": "The penalty is 10 percent.",
            "source_sentence": "The penalty is 10 percent.",
        }
    ])
    result = ClaimDecomposer(llm).decompose("The penalty is 10 percent.")

    assert result.claims[0].text == "The penalty is 10 percent."
