import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from verify.text_utils import build_premises, split_sentences
from verify.config import EvidenceSettings
from verify.labeller import label_claim
from verify.schemas import EvidenceItem, NLIResult


FIXTURE = (
    "B.4 Late assignment\n"
    "An assignment due at 5:00 p.m. is submitted 18 hours late. "
    "If the course outline has no stricter rule and no extension applies, "
    "the default penalty is 10% of available marks (Section 7.3).\n"
    "B.5 Conditional revaluation\n"
    "An application filed six calendar days after result publication is "
    "within the stated seven-day window, but it is eligible only if the "
    "programme permits revaluation for that assessment type (Section 8.3)."
)


def test_heading_fixture_premises_are_section_local() -> None:
    """A heading must not allow a window to span adjacent sections."""

    premises = build_premises(
        FIXTURE,
        "The default penalty is 10 percent of available marks.",
        max_premises=8,
        window=2,
    )

    assert any("If the course outline" in premise for premise in premises)
    assert all(
        not ("(Section 7.3)" in premise and "Conditional revaluation" in premise)
        for premise in premises
    )
    sentences = split_sentences(FIXTURE)
    assert any("5:00 p.m." in sentence for sentence in sentences)


def test_conflict_policy_variants() -> None:
    """The two policies should differ while same-premise conflict stays stable."""

    different_support = EvidenceItem(
        evidence_id="E001",
        chunk_id="c1",
        doc_name="policy.pdf",
        page_number=4,
        text="Students must maintain 75 percent attendance.",
        score=0.95,
        rank=1,
        in_original_retrieval=True,
        nli=NLIResult(
            entailment=0.99,
            neutral=0.01,
            contradiction=0.00,
            model_name="fake",
            key_premise="Students must maintain 75 percent attendance.",
        ),
        semantic_similarity=0.90,
    )
    contradictory = EvidenceItem(
        evidence_id="E002",
        chunk_id="c2",
        doc_name="policy.pdf",
        page_number=4,
        text="A different rule permits 60 percent attendance.",
        score=0.80,
        rank=2,
        in_original_retrieval=True,
        nli=NLIResult(
            entailment=0.10,
            neutral=0.20,
            contradiction=0.70,
            model_name="fake",
            key_premise="A different rule permits 60 percent attendance.",
            max_contradiction=0.70,
            max_contradiction_premise="A different rule permits 60 percent attendance.",
        ),
        semantic_similarity=0.60,
    )

    flag = EvidenceSettings(
        label_conflict_policy="flag_uncertain",
        label_conflict_threshold=0.50,
    )
    trust = EvidenceSettings(
        label_conflict_policy="trust_support",
        label_conflict_threshold=0.50,
    )
    flag_verdict = label_claim(
        "Students must maintain 75 percent attendance.",
        [different_support, contradictory],
        flag,
    )
    trust_verdict = label_claim(
        "Students must maintain 75 percent attendance.",
        [different_support, contradictory],
        trust,
    )

    assert flag_verdict.label.value == "UNCERTAIN"
    assert flag_verdict.conflict_detected is True
    assert trust_verdict.label.value == "SUPPORTED"
    assert trust_verdict.conflict_detected is True
