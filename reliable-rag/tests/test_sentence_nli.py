import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from verify.nli_scorer import TransformersNLIScorer
from verify.schemas import NLIResult
from verify.text_utils import build_premises, split_sentences


def test_split_sentences_does_not_split_decimal_reference_or_abbreviations() -> None:
    """Sentence splitting should preserve decimal and reference text."""

    text = (
        "The score is 75.5%. Section 4.1 applies. "
        "Use e.g. Dr. Rao at No. 2. The next rule starts."
    )
    sentences = split_sentences(text)

    assert any("75.5%" in sentence for sentence in sentences)
    assert any("Section 4.1" in sentence for sentence in sentences)
    assert any("e.g." in sentence and "Dr." in sentence for sentence in sentences)


def test_build_premises_prefers_overlap_deterministically() -> None:
    """Premises should be ranked by claim overlap and earlier position."""

    passage = (
        "The course begins in January. "
        "A student must attend 75 percent of eligible sessions. "
        "Attendance is checked every week."
    )
    premises = build_premises(
        passage,
        "A student must attend 75 percent of eligible sessions.",
        max_premises=2,
        window=2,
    )

    assert premises
    assert "A student must attend 75 percent" in premises[0]
    assert len(premises) <= 2


def test_score_passage_returns_best_entailment_and_contradiction() -> None:
    """Sentence-level scoring should select best entailment and contradiction."""

    class FakeSentenceNLI(TransformersNLIScorer):
        def __init__(self) -> None:
            self.model_name = "fake-nli"

        def score_pairs(self, pairs):
            results = []
            for premise, _claim in pairs:
                if "75 percent" in premise:
                    results.append(
                        NLIResult(
                            entailment=0.8,
                            neutral=0.1,
                            contradiction=0.1,
                            model_name="fake-nli",
                        )
                    )
                else:
                    results.append(
                        NLIResult(
                            entailment=0.1,
                            neutral=0.2,
                            contradiction=0.7,
                            model_name="fake-nli",
                        )
                    )
            return results

    scorer = FakeSentenceNLI()
    result = scorer.score_passage(
        "A student must attend 75 percent of eligible sessions. "
        "The student may skip every session.",
        "A student must attend 75 percent of eligible sessions.",
    )

    assert result.entailment >= 0.8
    assert result.key_premise
    assert result.max_contradiction == pytest.approx(0.7)
    assert result.max_contradiction_premise


def test_score_passage_empty_fallback_is_neutral() -> None:
    """Empty passage or claim should return a neutral-leaning result."""

    scorer = TransformersNLIScorer()
    result = scorer.score_passage("", "A student attends 75 percent.")

    assert result.entailment == pytest.approx(1.0 / 3.0)
    assert result.neutral == pytest.approx(1.0 / 3.0)
    assert result.contradiction == pytest.approx(1.0 / 3.0)
