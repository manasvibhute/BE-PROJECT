import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from verify.config import EvidenceSettings
from verify.labeller import label_claim, summarise
from verify.schemas import EvidenceItem, NLIResult


def evidence(
    evidence_id: str,
    entailment: float,
    neutral: float,
    contradiction: float,
    text: str,
    similarity: float | None = None,
    score: float = 0.9,
):
    """Create a deterministic evidence item for labeller tests."""

    return EvidenceItem(
        evidence_id=evidence_id,
        chunk_id=f"chunk-{evidence_id}",
        doc_name="policy.pdf",
        page_number=4,
        text=text,
        score=score,
        rank=1,
        in_original_retrieval=True,
        nli=NLIResult(
            entailment=entailment,
            neutral=neutral,
            contradiction=contradiction,
            model_name="fake-nli",
            key_premise=text,
            max_contradiction=contradiction,
            max_contradiction_premise=text,
        ),
        semantic_similarity=similarity,
    )


def test_no_evidence_is_unsupported_never_contradicted() -> None:
    """No evidence must not produce a contradicted label."""

    verdict = label_claim("A student must attend 75 percent.", [])
    assert verdict.label.value == "UNSUPPORTED"
    assert verdict.label.value != "CONTRADICTED"


def test_contradiction_rule_precedes_support() -> None:
    """Strong contradiction larger than entailment is contradicted."""

    item = evidence("E001", 0.30, 0.10, 0.80, "Attendance is 60 percent.")
    verdict = label_claim("Attendance is 75 percent.", [item])
    assert verdict.label.value == "CONTRADICTED"
    assert verdict.contradicting_evidence_id == "E001"


def test_support_rule_number_match() -> None:
    """Matching numbers with strong entailment are supported."""

    item = evidence("E001", 0.90, 0.05, 0.05, "Attendance is 75 percent.")
    verdict = label_claim("Attendance is 75 percent.", [item])
    assert verdict.label.value == "SUPPORTED"


def test_wrong_number_not_supported() -> None:
    """A 60 percent claim against 75 percent is not supported."""

    item = evidence("E001", 0.95, 0.03, 0.02, "Attendance is 75 percent.")
    verdict = label_claim("Attendance is 60 percent.", [item])
    assert verdict.label.value == "UNCERTAIN"
    assert verdict.number_check == "mismatch"


def test_low_support_is_unsupported() -> None:
    """Very weak support and low contradiction is unsupported."""

    item = evidence("E001", 0.10, 0.80, 0.10, "A student attends class.")
    verdict = label_claim("Projects are due on Friday.", [item])
    assert verdict.label.value == "UNSUPPORTED"


def test_mixed_signals_are_uncertain() -> None:
    """Intermediate probabilities are uncertain."""

    item = evidence("E001", 0.50, 0.30, 0.20, "Attendance is discussed.")
    verdict = label_claim("Attendance is 75 percent.", [item])
    assert verdict.label.value == "UNCERTAIN"


def test_threshold_setting_changes_label() -> None:
    """Changing support threshold should change the label."""

    item = evidence("E001", 0.75, 0.20, 0.05, "Attendance is 75 percent.")
    strict = EvidenceSettings(label_support_threshold=0.80)
    lenient = EvidenceSettings(label_support_threshold=0.70)
    assert label_claim("Attendance is 75 percent.", [item], strict).label.value == "UNCERTAIN"
    assert label_claim("Attendance is 75 percent.", [item], lenient).label.value == "SUPPORTED"


def test_reliability_is_clipped_and_deterministic() -> None:
    """Reliability stays between zero and one."""

    item = evidence("E001", 1.0, 0.0, 1.0, "Attendance is 75 percent.")
    verdict = label_claim("Attendance is 75 percent.", [item])
    assert 0.0 <= verdict.reliability_score <= 1.0
    assert label_claim("Attendance is 75 percent.", [item]).reliability_score == verdict.reliability_score


def test_summary() -> None:
    """Summary counts and one-line text are deterministic."""

    verdicts = [
        label_claim("75 percent", [evidence("E1", 0.9, 0.05, 0.05, "75 percent")]),
        label_claim("60 percent", [evidence("E2", 0.95, 0.02, 0.03, "75 percent")]),
    ]
    summary = summarise(verdicts)
    assert summary["counts"]["SUPPORTED"] >= 1
