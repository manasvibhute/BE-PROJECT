import sys
from pathlib import Path

import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag.schemas import Chunk, RetrievedChunk
from verify.evidence_retriever import EvidenceRetriever


class FakeEmbedder:
    """Fake embedder that records the claim query text."""

    def __init__(self) -> None:
        """Initialize query recording."""

        self.queries: list[str] = []

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Return a fake document embedding matrix."""

        return np.zeros((len(texts), 2), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        """Record and return a fake query embedding."""

        self.queries.append(text)
        return np.array([1.0, 0.0], dtype=np.float32)


class FakeVectorStore:
    """Fake vector store with configurable retrieved chunks."""

    def __init__(self, results: list[RetrievedChunk] | None = None) -> None:
        """Initialize fake search results."""

        self.results = results or []
        self.top_k_values: list[int] = []

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Return configured results in order."""

        self.top_k_values.append(top_k)
        return self.results[:top_k]


def make_chunk(chunk_id: str, doc_name: str = "resume.pdf") -> Chunk:
    """Create a chunk for evidence retrieval tests."""

    return Chunk(
        doc_name=doc_name,
        page_number=1,
        chunk_id=chunk_id,
        text=f"Text from {chunk_id}",
    )


def test_evidence_is_retrieved_per_claim_with_top_item_first() -> None:
    """The highest-scored chunk should be returned first."""

    store = FakeVectorStore(
        [
            RetrievedChunk(chunk=make_chunk("C2"), score=0.91),
            RetrievedChunk(chunk=make_chunk("C1"), score=0.73),
        ]
    )
    embedder = FakeEmbedder()

    evidence = EvidenceRetriever(embedder, store, top_k=3).retrieve(
        "Students maintain 75% attendance.",
        ["C1"],
    )

    assert evidence[0].chunk_id == "C2"
    assert evidence[0].rank == 1
    assert evidence[1].chunk_id == "C1"
    assert evidence[1].in_original_retrieval is True


def test_duplicate_chunk_ids_are_removed() -> None:
    """A repeated chunk ID should appear only once."""

    store = FakeVectorStore(
        [
            RetrievedChunk(chunk=make_chunk("C1"), score=0.90),
            RetrievedChunk(chunk=make_chunk("C1"), score=0.80),
            RetrievedChunk(chunk=make_chunk("C2"), score=0.70),
        ]
    )
    evidence = EvidenceRetriever(FakeEmbedder(), store, top_k=3).retrieve(
        "A claim",
        [],
    )

    assert [item.chunk_id for item in evidence] == ["C1", "C2"]


def test_scores_descend() -> None:
    """Evidence scores should remain in descending rank order."""

    store = FakeVectorStore(
        [
            RetrievedChunk(chunk=make_chunk("C3"), score=0.95),
            RetrievedChunk(chunk=make_chunk("C2"), score=0.82),
            RetrievedChunk(chunk=make_chunk("C1"), score=0.61),
        ]
    )
    evidence = EvidenceRetriever(FakeEmbedder(), store, top_k=3).retrieve(
        "A claim",
        [],
    )

    assert [item.score for item in evidence] == [0.95, 0.82, 0.61]


def test_original_retrieval_flag_is_correct() -> None:
    """Only chunks in the user's original retrieval should be flagged."""

    store = FakeVectorStore(
        [
            RetrievedChunk(chunk=make_chunk("C1"), score=0.88),
            RetrievedChunk(chunk=make_chunk("C2"), score=0.77),
        ]
    )
    evidence = EvidenceRetriever(FakeEmbedder(), store, top_k=3).retrieve(
        "A claim",
        ["C1"],
    )

    assert evidence[0].in_original_retrieval is True
    assert evidence[1].in_original_retrieval is False


def test_passage_markers_are_removed_from_query_not_claim() -> None:
    """Markers should be cleaned only from the embedding query."""

    embedder = FakeEmbedder()
    store = FakeVectorStore([])
    claim = "Maintain 75% attendance (1, 3, and 4) [2]."

    evidence = EvidenceRetriever(embedder, store, top_k=3).retrieve(
        claim,
        [],
    )

    assert evidence == []
    assert embedder.queries == ["Maintain 75% attendance ."]


@pytest.mark.parametrize("claim", ["", "   ", "\n"])
def test_empty_claim_returns_no_evidence(claim: str) -> None:
    """Empty claims should not be embedded or searched."""

    embedder = FakeEmbedder()
    store = FakeVectorStore([])

    evidence = EvidenceRetriever(embedder, store, top_k=3).retrieve(
        claim,
        [],
    )

    assert evidence == []
    assert embedder.queries == []
    assert store.top_k_values == []


def test_empty_index_returns_no_evidence() -> None:
    """An empty fake index should be handled as no evidence."""

    evidence = EvidenceRetriever(
        FakeEmbedder(),
        FakeVectorStore([]),
        top_k=3,
    ).retrieve("A claim", [])

    assert evidence == []