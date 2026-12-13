from enum import Enum
from typing import Literal

from pydantic import BaseModel


class NLIResult(BaseModel):
    """Probabilities from a meaning check for one passage and claim."""

    entailment: float
    neutral: float
    contradiction: float
    model_name: str
    key_premise: str | None = None
    max_contradiction: float | None = None
    max_contradiction_premise: str | None = None


class NLISummary(BaseModel):
    """Summary of strongest NLI outcomes across one claim's passages."""

    best_support_evidence_id: str | None = None
    best_support_probability: float | None = None
    strongest_contradiction_evidence_id: str | None = None
    strongest_contradiction_probability: float | None = None


class ClaimLabel(str, Enum):
    """Final plain label for a claim."""

    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    UNSUPPORTED = "UNSUPPORTED"
    UNCERTAIN = "UNCERTAIN"


class ClaimVerdict(BaseModel):
    """Pure labelling result for one claim."""

    claim_id: str
    label: ClaimLabel
    reliability_score: float
    reasons: list[str]
    supporting_evidence_id: str | None = None
    contradicting_evidence_id: str | None = None
    number_check: Literal["match", "mismatch", "not_applicable"]
    source: dict[str, str | int] | None = None
    conflict_detected: bool = False
    conflicting_sentence: str | None = None


class EvidenceItem(BaseModel):
    """One retrieved passage matching a factual claim."""

    evidence_id: str
    chunk_id: str
    doc_name: str
    page_number: int
    text: str
    score: float
    rank: int
    in_original_retrieval: bool
    nli: NLIResult | None = None
    semantic_similarity: float | None = None


class ClaimEvidence(BaseModel):
    """Evidence retrieval summary for one claim."""

    claim_id: str
    evidence: list[EvidenceItem]
    retrieval_confidence: float | None
    duplicates_removed: int = 0
    nli_summary: NLISummary | None = None


class Claim(BaseModel):
    """One atomic factual claim and the sentence it came from."""

    claim_id: str
    text: str
    source_sentence: str
    evidence: list[EvidenceItem] | None = None
    retrieval_confidence: float | None = None
    duplicates_removed: int = 0
    nli_summary: NLISummary | None = None
    verdict: ClaimVerdict | None = None


class DecompositionResult(BaseModel):
    """Result of splitting an answer into factual claims."""

    original_answer: str
    claims: list[Claim]
    method: Literal["llm", "fallback"]
    warnings: list[str]
    ignored_references: list[str] = []

