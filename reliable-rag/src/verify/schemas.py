from typing import Literal

from pydantic import BaseModel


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


class ClaimEvidence(BaseModel):
    """Evidence retrieval summary for one claim."""

    claim_id: str
    evidence: list[EvidenceItem]
    retrieval_confidence: float | None
    duplicates_removed: int = 0


class Claim(BaseModel):
    """One atomic factual claim and the sentence it came from."""

    claim_id: str
    text: str
    source_sentence: str
    evidence: list[EvidenceItem] | None = None
    retrieval_confidence: float | None = None
    duplicates_removed: int = 0


class DecompositionResult(BaseModel):
    """Result of splitting an answer into factual claims."""

    original_answer: str
    claims: list[Claim]
    method: Literal["llm", "fallback"]
    warnings: list[str]
    ignored_references: list[str] = []