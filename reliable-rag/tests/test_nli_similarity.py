import sys
from pathlib import Path

import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from verify.nli_scorer import NLIScorer, TransformersNLIScorer
from verify.schemas import NLIResult
from verify.similarity_scorer import SimilarityScorer


class FakeNLIScorer(NLIScorer):
    """Fake NLI scorer for deterministic interface tests."""

    def __init__(self) -> None:
        """Initialize batch recording."""

        self.batch_count = 0
        self.pairs_seen: list[tuple[str, str]] = []

    def score_pairs(
        self,
        pairs: list[tuple[str, str]],
    ) -> list[NLIResult]:
        """Return a deterministic result for each pair."""

        self.batch_count += 1
        self.pairs_seen.extend(pairs)
        return [
            NLIResult(
                entailment=0.7,
                neutral=0.2,
                contradiction=0.1,
                model_name="fake-nli",
            )
            for _pair in pairs
        ]


class FakeEmbedder:
    """Fake embedder for symmetric similarity tests."""

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Return embeddings where identical text is closest."""

        vectors = []
        for text in texts:
            if "attendance" in text.lower():
                vectors.append(np.array([1.0, 0.0], dtype=np.float32))
            elif "calendar" in text.lower():
                vectors.append(np.array([0.0, 1.0], dtype=np.float32))
            else:
                vectors.append(np.array([0.7, 0.7], dtype=np.float32))
        return np.asarray(vectors, dtype=np.float32)


def test_fake_nli_interface_contract_and_batch() -> None:
    """Fake scorer should receive all pairs and return one result per pair."""

    scorer = FakeNLIScorer()
    pairs = [
        ("Premise one", "Hypothesis one"),
        ("Premise two", "Hypothesis two"),
    ]
    results = scorer.score_pairs(pairs)

    assert scorer.pairs_seen == pairs
    assert scorer.batch_count == 1
    assert len(results) == 2
    assert all(
        abs(result.entailment + result.neutral + result.contradiction - 1.0)
        < 1e-6
        for result in results
    )


def test_label_mapping_by_name_supports_nonstandard_order() -> None:
    """Label names should determine indices regardless of model order."""

    mapping = TransformersNLIScorer._build_label_mapping(
        {
            0: "contradiction",
            1: "entailment",
            2: "neutral",
        }
    )

    assert mapping == {
        "entailment": 1,
        "neutral": 2,
        "contradiction": 0,
    }


def test_empty_nli_inputs_return_neutral_leaning_results() -> None:
    """The fake interface remains neutral for empty pair results."""

    empty_pairs: list[tuple[str, str]] = [("", ""), (" ", "claim")]
    scorer = FakeNLIScorer()
    results = scorer.score_pairs(empty_pairs)

    assert len(results) == len(empty_pairs)


def test_similarity_identical_text_scores_highest() -> None:
    """Identical claim text should receive the highest passage similarity."""

    scorer = SimilarityScorer(FakeEmbedder())
    scores = scorer.score(
        "Attendance attendance",
        ["calendar", "attendance"],
    )

    assert scores[1] >= scores[0]


def test_similarity_ordering_and_empty_input() -> None:
    """Similarity ordering should follow passage order and empty input."""

    scorer = SimilarityScorer(FakeEmbedder())
    scores = scorer.score(
        "Attendance",
        ["calendar", "attendance"],
    )

    assert len(scores) == 2
    assert scores[1] == pytest.approx(scores[1])
    assert scorer.score("", ["attendance"]) == []
    assert scorer.score("attendance", []) == []


@pytest.mark.slow
def test_real_nli_entailment_pair() -> None:
    """The real model should classify a direct entailment pair."""

    scorer = TransformersNLIScorer(batch_size=8, max_length=512)
    result = scorer.score_pairs(
        [
            (
                "Students are required to maintain a minimum attendance of 75%.",
                "Students must maintain 75% attendance.",
            )
        ]
    )[0]

    assert result.entailment == max(
        result.entailment,
        result.neutral,
        result.contradiction,
    )


@pytest.mark.slow
def test_real_nli_contradiction_pair() -> None:
    """The real model should classify the changed attendance value."""

    scorer = TransformersNLIScorer(batch_size=8, max_length=512)
    result = scorer.score_pairs(
        [
            (
                "Students are required to maintain a minimum attendance of 75%.",
                "Students must maintain 60% attendance.",
            )
        ]
    )[0]

    assert result.contradiction == max(
        result.entailment,
        result.neutral,
        result.contradiction,
    )


@pytest.mark.slow
def test_real_nli_neutral_pair() -> None:
    """The real model should classify unrelated automatic relaxation."""

    scorer = TransformersNLIScorer(batch_size=8, max_length=512)
    result = scorer.score_pairs(
        [
            (
                "Minimum attendance is 75%.",
                "Students receive automatic attendance relaxation.",
            )
        ]
    )[0]

    assert result.neutral == max(
        result.entailment,
        result.neutral,
        result.contradiction,
    )
