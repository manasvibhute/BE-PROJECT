import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag.schemas import Chunk, RetrievedChunk
from verify.evidence_retriever import EvidenceRetriever, is_near_duplicate


class FakeEmbedder:
    """Fake embedder for evidence deduplication tests."""

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Return a fake document embedding matrix."""

        return np.zeros((len(texts), 2), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        """Return a fake claim query embedding."""

        return np.array([1.0, 0.0], dtype=np.float32)


class FakeVectorStore:
    """Fake vector store with ordered candidates."""

    def __init__(self, candidates: list[RetrievedChunk]) -> None:
        """Initialize candidate order."""

        self.candidates = candidates

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Return candidates up to the requested count."""

        return self.candidates[:top_k]


def chunk(chunk_id: str, text: str, page: int = 1) -> Chunk:
    """Create a chunk for a deduplication test."""

    return Chunk(
        doc_name="document.pdf",
        page_number=page,
        chunk_id=chunk_id,
        text=text,
    )


def test_overlapping_chunks_yield_one_result() -> None:
    """Near-duplicate chunks on one page should be reduced to one."""

    store = FakeVectorStore(
        [
            RetrievedChunk(
                chunk=chunk("C1", "Students maintain 75 percent attendance throughout the term."),
                score=0.95,
            ),
            RetrievedChunk(
                chunk=chunk("C2", "Students maintain 75 percent attendance throughout the term."),
                score=0.91,
            ),
        ]
    )
    retriever = EvidenceRetriever(
        FakeEmbedder(),
        store,
        top_k=3,
        candidate_k=10,
        dedup_overlap=0.6,
    )

    evidence = retriever.retrieve("Students maintain 75 percent attendance.", [])

    assert len(evidence) == 1
    assert retriever.duplicates_removed == 1


def test_different_chunks_from_same_page_are_kept() -> None:
    """Different passages on the same page should remain evidence."""

    store = FakeVectorStore(
        [
            RetrievedChunk(chunk=chunk("C1", "Students maintain 75 percent attendance."), score=0.90),
            RetrievedChunk(chunk=chunk("C2", "Projects are submitted every Friday."), score=0.80),
        ]
    )
    evidence = EvidenceRetriever(
        FakeEmbedder(),
        store,
        top_k=3,
        candidate_k=10,
        dedup_overlap=0.6,
    ).retrieve("Attendance policy", [])

    assert len(evidence) == 2


def test_different_pages_are_never_duplicates() -> None:
    """Identical text on different pages must stay separate."""

    assert is_near_duplicate(
        "Students maintain attendance.",
        "Students maintain attendance.",
        "document.pdf",
        "document.pdf",
        1,
        2,
        0.6,
    ) is False


def test_strongest_passage_always_first() -> None:
    """Candidate score order should determine first evidence rank."""

    store = FakeVectorStore(
        [
            RetrievedChunk(chunk=chunk("C1", "First meaningful passage."), score=0.99),
            RetrievedChunk(chunk=chunk("C2", "Second meaningful passage."), score=0.70),
        ]
    )
    evidence = EvidenceRetriever(
        FakeEmbedder(),
        store,
        top_k=3,
    ).retrieve("Meaningful passage", [])

    assert evidence[0].chunk_id == "C1"
    assert evidence[0].rank == 1


def test_top_k_is_respected() -> None:
    """Evidence selection must stop at evidence_top_k."""

    store = FakeVectorStore(
        [
            RetrievedChunk(chunk=chunk("C1", "Alpha policy text."), score=0.90),
            RetrievedChunk(chunk=chunk("C2", "Beta policy text."), score=0.80),
            RetrievedChunk(chunk=chunk("C3", "Gamma policy text."), score=0.70),
        ]
    )
    evidence = EvidenceRetriever(
        FakeEmbedder(),
        store,
        top_k=2,
        candidate_k=10,
    ).retrieve("Policy", [])

    assert len(evidence) == 2


def test_no_duplicates_preserves_previous_behavior() -> None:
    """Distinct passages should keep their previous score order."""

    store = FakeVectorStore(
        [
            RetrievedChunk(chunk=chunk("C1", "Attendance is required."), score=0.88),
            RetrievedChunk(chunk=chunk("C2", "Exams begin in May."), score=0.77),
        ]
    )
    retriever = EvidenceRetriever(
        FakeEmbedder(),
        store,
        top_k=3,
        candidate_k=10,
    )
    evidence = retriever.retrieve("Student calendar", [])

    assert [item.chunk_id for item in evidence] == ["C1", "C2"]
    assert [item.score for item in evidence] == [0.88, 0.77]
    assert retriever.duplicates_removed == 0
