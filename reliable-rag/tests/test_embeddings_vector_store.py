import sys
from pathlib import Path

import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag.embeddings import SentenceTransformerEmbedder
from rag.schemas import Chunk
from rag.vector_store import FAISSVectorStore


def fake_embedding(text: str) -> np.ndarray:
    if "attendance" in text.lower():
        return np.array([0.9, 0.1], dtype=np.float32)
    if "weather" in text.lower():
        return np.array([0.1, 0.9], dtype=np.float32)
    return np.array([0.5, 0.5], dtype=np.float32)


def test_search_empty_oversized_and_metadata(tmp_path: Path) -> None:
    empty = FAISSVectorStore(dimension=2)
    assert empty.search(np.array([1.0, 0.0], dtype=np.float32), 10) == []

    chunks = [
        Chunk(
            doc_name="policy.pdf",
            page_number=3,
            chunk_id="policy.pdf_p3_c1",
            text="Attendance requires 75% attendance.",
        ),
        Chunk(
            doc_name="notes.pdf",
            page_number=8,
            chunk_id="notes.pdf_p8_c1",
            text="The weather is sunny.",
        ),
    ]
    embeddings = np.vstack([fake_embedding(chunk.text) for chunk in chunks])

    store = FAISSVectorStore()
    store.add(chunks, embeddings)
    results = store.search(fake_embedding(chunks[0].text), top_k=10)

    assert len(results) == 2
    assert results[0].chunk.text == chunks[0].text
    assert results[0].chunk.doc_name == "policy.pdf"
    assert results[0].chunk.page_number == 3
    assert results[0].chunk.chunk_id == "policy.pdf_p3_c1"
    assert [result.score for result in results] == sorted(
        [result.score for result in results],
        reverse=True,
    )


def test_save_load_identical_search_and_dimension_mismatch(tmp_path: Path) -> None:
    chunks = [
        Chunk(doc_name="a.pdf", page_number=1, chunk_id="a.pdf_p1_c1", text="attendance"),
        Chunk(doc_name="b.pdf", page_number=2, chunk_id="b.pdf_p2_c1", text="weather"),
    ]
    embeddings = np.vstack([fake_embedding(chunk.text) for chunk in chunks])

    store = FAISSVectorStore()
    store.add(chunks, embeddings)
    query = fake_embedding("attendance")
    before = store.search(query, top_k=2)

    save_path = tmp_path / "vector_index"
    store.save(save_path)
    loaded = FAISSVectorStore.load(save_path)
    after = loaded.search(query, top_k=2)

    assert [
        (item.chunk.chunk_id, item.chunk.doc_name, item.chunk.page_number, item.score)
        for item in before
    ] == [
        (item.chunk.chunk_id, item.chunk.doc_name, item.chunk.page_number, item.score)
        for item in after
    ]

    with pytest.raises(ValueError, match="dimension mismatch"):
        loaded.search(np.array([1.0, 0.0, 0.0], dtype=np.float32), 1)


def test_loading_missing_index_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="FAISS index not found"):
        FAISSVectorStore.load(tmp_path / "missing_index")


@pytest.mark.slow
def test_real_model_retrieves_attendance_requirement() -> None:
    embedder = SentenceTransformerEmbedder(device="cpu")
    chunks = [
        Chunk(
            doc_name="rules.pdf",
            page_number=1,
            chunk_id="rules.pdf_p1_c1",
            text="The minimum attendance requirement is 75%.",
        ),
        Chunk(
            doc_name="weather.pdf",
            page_number=1,
            chunk_id="weather.pdf_p1_c1",
            text="Heavy rain is forecast for tomorrow.",
        ),
    ]

    document_vectors = embedder.embed_documents([chunk.text for chunk in chunks])
    query_vector = embedder.embed_query("minimum attendance requirement")
    store = FAISSVectorStore()
    store.add(chunks, document_vectors)
    results = store.search(query_vector, top_k=2)

    assert results[0].chunk.chunk_id == "rules.pdf_p1_c1"
    assert results[0].score > results[1].score
