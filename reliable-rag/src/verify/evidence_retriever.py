import logging
from typing import Iterable

import numpy as np

from rag.embeddings import Embedder
from rag.vector_store import FAISSVectorStore

from .config import EvidenceSettings
from .schemas import EvidenceItem
from .text_utils import strip_reference_markers


logger = logging.getLogger(__name__)

def longest_shared_word_sequence(left: str, right: str) -> int:
    """Return the longest contiguous shared word-sequence length."""

    left_words = str(left or "").lower().split()
    right_words = str(right or "").lower().split()
    if not left_words or not right_words:
        return 0

    previous = [0] * (len(right_words) + 1)
    longest = 0
    for left_word in left_words:
        current = [0] * (len(right_words) + 1)
        for index, right_word in enumerate(right_words, start=1):
            if left_word == right_word:
                current[index] = previous[index - 1] + 1
                longest = max(longest, current[index])
        previous = current
    return longest


def is_near_duplicate(
    left_text: str,
    right_text: str,
    left_doc_name: str = "",
    right_doc_name: str = "",
    left_page_number: int | None = None,
    right_page_number: int | None = None,
    overlap_threshold: float = 0.6,
) -> bool:
    """Return whether two passages are near-duplicates on one page."""

    if (
        left_doc_name != right_doc_name
        or left_page_number != right_page_number
    ):
        return False

    left = str(left_text or "").strip()
    right = str(right_text or "").strip()
    if not left or not right:
        return False
    if left.lower() in right.lower() or right.lower() in left.lower():
        return True

    shorter_length = min(len(left.split()), len(right.split()))
    if shorter_length < 5:
        return False
    shared_length = longest_shared_word_sequence(left, right)
    return shared_length / shorter_length >= overlap_threshold


class EvidenceRetriever:
    """Retrieve document passages that match one factual claim."""

    def __init__(
        self,
        embedder: Embedder,
        vector_store: FAISSVectorStore,
        top_k: int | None = None,
        candidate_k: int | None = None,
        dedup_overlap: float | None = None,
    ) -> None:
        """Initialize evidence retrieval dependencies and top-k setting."""

        settings = EvidenceSettings()
        self.embedder = embedder
        self.vector_store = vector_store
        self.top_k = top_k if top_k is not None else settings.evidence_top_k
        self.candidate_k = (
            candidate_k
            if candidate_k is not None
            else settings.evidence_candidate_k
        )
        self.dedup_overlap = (
            dedup_overlap
            if dedup_overlap is not None
            else settings.evidence_dedup_overlap
        )
        self.duplicates_removed = 0
        if self.top_k <= 0:
            raise ValueError("evidence_top_k must be greater than zero")
        if self.candidate_k <= 0:
            raise ValueError("evidence_candidate_k must be greater than zero")
        if not 0.0 <= self.dedup_overlap <= 1.0:
            raise ValueError("evidence_dedup_overlap must be between 0 and 1")

    def retrieve(
        self,
        claim_text: str,
        original_chunk_ids: Iterable[str] | None = None,
    ) -> list[EvidenceItem]:
        """Retrieve unique evidence passages for a claim."""

        self.duplicates_removed = 0
        normalized_claim = (claim_text or "").strip()
        if not normalized_claim:
            return []

        cleaned_query = self.clean_query(normalized_claim)
        if not cleaned_query:
            return []

        try:
            query_embedding = self.embedder.embed_query(cleaned_query)
        except Exception as error:
            logger.warning("Evidence query embedding failed: %s", error)
            return []

        try:
            retrieved = self.vector_store.search(
                np.asarray(query_embedding, dtype=np.float32),
                self.candidate_k,
            )
        except Exception as error:
            logger.warning("Evidence vector search failed: %s", error)
            return []

        original_ids = set(original_chunk_ids or [])
        evidence: list[EvidenceItem] = []
        seen_chunk_ids: set[str] = set()
        for retrieved_chunk in sorted(retrieved, key=lambda item: item.score, reverse=True):
            chunk = retrieved_chunk.chunk
            if chunk.chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk.chunk_id)
            duplicate = any(
                is_near_duplicate(
                    selected.text,
                    chunk.text,
                    selected.doc_name,
                    chunk.doc_name,
                    selected.page_number,
                    chunk.page_number,
                    self.dedup_overlap,
                )
                for selected in evidence
            )
            if duplicate:
                self.duplicates_removed += 1
                continue
            evidence.append(
                EvidenceItem(
                    evidence_id=f"E{len(evidence) + 1:03d}",
                    chunk_id=chunk.chunk_id,
                    doc_name=chunk.doc_name,
                    page_number=chunk.page_number,
                    text=chunk.text,
                    score=float(retrieved_chunk.score),
                    rank=len(evidence) + 1,
                    in_original_retrieval=chunk.chunk_id in original_ids,
                )
            )
            if len(evidence) >= self.top_k:
                break

        return evidence

    def clean_query(self, claim_text: str) -> str:
        """Remove passage markers from a claim before embedding."""

        cleaned, removed_references = strip_reference_markers(claim_text)
        if removed_references and cleaned.endswith("."):
            cleaned = f"{cleaned[:-1]} ."
        return cleaned