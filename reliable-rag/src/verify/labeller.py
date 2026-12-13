import re
from collections import Counter

from .config import EvidenceSettings
from .schemas import ClaimLabel, ClaimVerdict, EvidenceItem
from .text_utils import strip_reference_markers


def _numbers(text: str) -> set[float]:
    """Normalize numbers and percentages for comparison."""

    cleaned, _references = strip_reference_markers(text)
    values: set[float] = set()
    for match in re.findall(r"\b\d+(?:\.\d+)?(?:\s*percent|%)?", cleaned.lower()):
        token = re.sub(r"\s*percent", "", match).replace("%", "")
        try:
            values.add(float(token))
        except ValueError:
            continue
    return values


def label_claim(
    claim_text: str,
    evidence_items: list[EvidenceItem],
    settings: EvidenceSettings | None = None,
) -> ClaimVerdict:
    """Apply deterministic claim labelling rules."""

    config = settings or EvidenceSettings()
    if not evidence_items:
        return ClaimVerdict(
            claim_id="",
            label=ClaimLabel.UNSUPPORTED,
            reliability_score=0.0,
            reasons=["No evidence passages were found."],
            supporting_evidence_id=None,
            contradicting_evidence_id=None,
            number_check="not_applicable",
            source=None,
        )

    with_nli = [
        item for item in evidence_items
        if item.nli is not None
    ]
    if not with_nli:
        return ClaimVerdict(
            claim_id="",
            label=ClaimLabel.UNSUPPORTED,
            reliability_score=0.0,
            reasons=["NLI results are unavailable for every passage."],
            supporting_evidence_id=None,
            contradicting_evidence_id=None,
            number_check="not_applicable",
            source=None,
        )

    best_support = max(
        with_nli,
        key=lambda item: (item.nli.entailment, -item.rank),
    )
    strongest_contradiction = max(
        with_nli,
        key=lambda item: (item.nli.contradiction, -item.rank),
    )
    best_entailment = best_support.nli.entailment
    max_contradiction = strongest_contradiction.nli.contradiction

    if (
        max_contradiction >= config.label_contradiction_threshold
        and max_contradiction > best_entailment
    ):
        return ClaimVerdict(
            claim_id="",
            label=ClaimLabel.CONTRADICTED,
            reliability_score=_reliability(
                best_entailment,
                best_support.semantic_similarity,
                best_support.score,
                max_contradiction,
                config,
            ),
            reasons=["A passage has stronger contradiction than support."],
            supporting_evidence_id=None,
            contradicting_evidence_id=strongest_contradiction.evidence_id,
            number_check=_number_check(claim_text, best_support),
            source={
                "doc_name": strongest_contradiction.doc_name,
                "page_number": strongest_contradiction.page_number,
            },
        )

    if best_entailment >= config.label_support_threshold:
        number_check = _number_check(claim_text, best_support)
        if number_check == "mismatch":
            return ClaimVerdict(
                claim_id="",
                label=ClaimLabel.UNCERTAIN,
                reliability_score=_reliability(
                    best_entailment,
                    best_support.semantic_similarity,
                    best_support.score,
                    max_contradiction,
                    config,
                ),
                reasons=["numbers differ"],
                supporting_evidence_id=best_support.evidence_id,
                contradicting_evidence_id=None,
                number_check="mismatch",
                source={
                    "doc_name": best_support.doc_name,
                    "page_number": best_support.page_number,
                },
                conflict_detected=False,
                conflicting_sentence=None,
            )
        conflict_detected = False
        conflicting_sentence = None
        if (
            max_contradiction >= config.label_conflict_threshold
            and strongest_contradiction.evidence_id != best_support.evidence_id
        ):
            conflict_detected = True
            conflicting_sentence = (
                strongest_contradiction.nli.max_contradiction_premise
                or strongest_contradiction.nli.key_premise
                or strongest_contradiction.text
            )
            conflict_reason = (
                "Strong support found, but another sentence scored "
                f"{round(max_contradiction * 100):d} percent opposite. "
                "It may be a different situation; check the source."
            )
            if config.label_conflict_policy == "flag_uncertain":
                return ClaimVerdict(
                    claim_id="",
                    label=ClaimLabel.UNCERTAIN,
                    reliability_score=_reliability(
                        best_entailment,
                        best_support.semantic_similarity,
                        best_support.score,
                        max_contradiction,
                        config,
                    ),
                    reasons=[conflict_reason],
                    supporting_evidence_id=best_support.evidence_id,
                    contradicting_evidence_id=strongest_contradiction.evidence_id,
                    number_check=number_check,
                    source={
                        "doc_name": best_support.doc_name,
                        "page_number": best_support.page_number,
                    },
                    conflict_detected=True,
                    conflicting_sentence=conflicting_sentence,
                )
        reasons = ["The strongest passage states this claim."]
        if conflict_detected:
            reasons.append(
                "Strong support found, but another sentence scored "
                f"{round(max_contradiction * 100):d} percent opposite. "
                "It may be a different situation; check the source."
            )
        return ClaimVerdict(
            claim_id="",
            label=ClaimLabel.SUPPORTED,
            reliability_score=_reliability(
                best_entailment,
                best_support.semantic_similarity,
                best_support.score,
                max_contradiction,
                config,
            ),
            reasons=reasons,
            supporting_evidence_id=best_support.evidence_id,
            contradicting_evidence_id=None,
            number_check=number_check,
            source={
                "doc_name": best_support.doc_name,
                "page_number": best_support.page_number,
            },
            conflict_detected=conflict_detected,
            conflicting_sentence=conflicting_sentence,
        )

    if (
        best_entailment <= config.label_low_support_threshold
        and max_contradiction < 0.5
    ):
        return ClaimVerdict(
            claim_id="",
            label=ClaimLabel.UNSUPPORTED,
            reliability_score=_reliability(
                best_entailment,
                best_support.semantic_similarity,
                best_support.score,
                max_contradiction,
                config,
            ),
            reasons=["Passages found but none state this."],
            supporting_evidence_id=None,
            contradicting_evidence_id=None,
            number_check=_number_check(claim_text, best_support),
            source=None,
        )

    return ClaimVerdict(
        claim_id="",
        label=ClaimLabel.UNCERTAIN,
        reliability_score=_reliability(
            best_entailment,
            best_support.semantic_similarity,
            best_support.score,
            max_contradiction,
            config,
        ),
        reasons=["signals are mixed or weak"],
        supporting_evidence_id=best_support.evidence_id,
        contradicting_evidence_id=None,
        number_check=_number_check(claim_text, best_support),
        source={
            "doc_name": best_support.doc_name,
            "page_number": best_support.page_number,
        },
    )


def _number_check(claim_text: str, evidence: EvidenceItem) -> str:
    """Compare claim numbers with the best passage/key premise."""

    claim_numbers = _numbers(claim_text)
    if not claim_numbers:
        return "not_applicable"
    key_premise = (
        evidence.nli.key_premise
        if evidence.nli is not None
        else None
    )
    passage_numbers = _numbers(key_premise or evidence.text)
    if claim_numbers <= passage_numbers:
        return "match"
    return "mismatch"


def _reliability(
    entailment: float,
    similarity: float | None,
    retrieval: float,
    contradiction: float,
    config: EvidenceSettings,
) -> float:
    """Compute a clipped additive reliability score."""

    score = (
        config.w_entailment * entailment
        + config.w_similarity * max(0.0, similarity or 0.0)
        + config.w_retrieval * retrieval
        - config.w_contradiction * contradiction
    )
    return max(0.0, min(1.0, score))


def summarise(verdicts: list[ClaimVerdict]) -> dict[str, object]:
    """Count labels and produce a one-line plain summary."""

    counts = Counter(verdict.label.value for verdict in verdicts)
    total = len(verdicts)
    supported = counts["SUPPORTED"]
    unsupported = counts["UNSUPPORTED"]
    contradicted = counts["CONTRADICTED"]
    uncertain = counts["UNCERTAIN"]
    return {
        "counts": {
            "SUPPORTED": supported,
            "CONTRADICTED": contradicted,
            "UNSUPPORTED": unsupported,
            "UNCERTAIN": uncertain,
        },
        "summary": (
            f"{supported} of {total} claims supported"
            + (f", {unsupported} unsupported" if unsupported else "")
            + (f", {contradicted} contradicted" if contradicted else "")
            + (f", {uncertain} uncertain" if uncertain else "")
        ),
    }
