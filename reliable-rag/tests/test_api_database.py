import sys
from pathlib import Path

import fitz
import numpy as np
from fastapi.testclient import TestClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from api.main import create_app
from rag import database
from rag.config import Settings
from rag.llm import LLMClient
from rag.pipeline import RAGPipeline
from rag.schemas import Chunk
from rag.vector_store import FAISSVectorStore


class FakeEmbedder:
    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.vstack([
            np.array([1.0, 0.0], dtype=np.float32)
            if "75%" in text
            else np.array([0.0, 1.0], dtype=np.float32)
            for text in texts
        ])

    def embed_query(self, text: str) -> np.ndarray:
        return np.array([1.0, 0.0], dtype=np.float32)


class FakeLLM(LLMClient):
    def __init__(self) -> None:
        self.model_name = "fake-model"
        self.calls = 0

    def generate(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float | None = None,
    ) -> str:
        self.calls += 1
        if "Reply with only YES or NO." in prompt:
            return "YES"
        return "Attendance is 75%."


def create_generated_pdf(path: Path) -> bytes:
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "Minimum attendance requirement is 75%.")
    document.save(path)
    document.close()
    return path.read_bytes()


def test_api_upload_ask_duplicate_delete_and_logs(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    index_dir = tmp_path / "index"
    raw_dir.mkdir()
    index_dir.mkdir()
    db_path = tmp_path / "rag.db"
    settings = Settings(
        _env_file=None,
        raw_pdf_dir=raw_dir,
        index_dir=index_dir,
        database_path=db_path,
        max_upload_size_mb=50,
        use_llm_gate=False,
    )
    llm = FakeLLM()
    pipeline = RAGPipeline(
        FakeEmbedder(),
        FAISSVectorStore(),
        llm,
        top_k=4,
        index_dir=index_dir,
        settings=settings,
    )
    application = create_app(settings=settings, pipeline=pipeline)

    pdf_path = tmp_path / "attendance.pdf"
    pdf_bytes = create_generated_pdf(pdf_path)

    with TestClient(application) as client:
        root = client.get("/")
        assert root.status_code == 404
        assert client.get("/static/styles.css").status_code == 404

        upload = client.post(
            "/upload",
            files={"files": ("attendance.pdf", pdf_bytes, "application/pdf")},
        )
        assert upload.status_code == 200
        assert upload.json()["files"][0]["status"] == "uploaded"

        duplicate = client.post(
            "/upload",
            files={"files": ("attendance.pdf", pdf_bytes, "application/pdf")},
        )
        assert duplicate.status_code == 200
        assert duplicate.json()["files"][0]["status"] == "uploaded"

        ask = client.post(
            "/ask",
            json={
                "question": "What is the attendance requirement?",
                "top_k": 2,
                "context_mode": "force_context",
            },
        )
        assert ask.status_code == 200
        body = ask.json()
        assert body["answer"] == "Attendance is 75%."
        assert body["sources"]
        assert body["sources"][0]["page_number"] == 1
        assert body["question"] == "What is the attendance requirement?"
        assert body["generation_path"] == "context"
        assert body["gate_best_score"] is not None
        assert body["retrieved_chunks"][0]["text"] == (
            "Minimum attendance requirement is 75%."
        )
        assert set(body["retrieved_chunks"][0]) == {
            "doc_name",
            "page_number",
            "chunk_id",
            "text",
            "score",
        }
        assert body["model_name"] == "fake-model"
        assert set(body) == {
            "question",
            "answer",
            "retrieved_chunks",
            "sources",
            "generation_path",
            "gate_best_score",
            "model_name",
            "latency_seconds",
        }

        decomposition = client.post(
            "/decompose",
            json={
                "answer": body["answer"],
                "original_chunk_ids": [
                    source["chunk_id"]
                    for source in body["sources"]
                ],
            },
        )
        assert decomposition.status_code == 200
        decomposition_body = decomposition.json()
        assert decomposition_body["method"] in {"llm", "fallback"}
        assert len(decomposition_body["claims"]) >= 1
        assert all(
            "evidence" in claim
            and "retrieval_confidence" in claim
            for claim in decomposition_body["claims"]
        )
        assert "stages_completed" in decomposition_body
        assert decomposition_body["stages_completed"] == [
            "decomposition",
            "evidence_retrieval",
        ]

        logs = database.list_query_logs(db_path)
        assert len(logs) == 1
        assert logs[0]["question"] == "What is the attendance requirement?"

        documents = client.get("/documents").json()["documents"]
        assert len(documents) == 1
        document_id = documents[0]["id"]

        deleted = client.delete(f"/documents/{document_id}")
        assert deleted.status_code == 200
        assert client.get("/documents").json()["documents"] == []


def test_upload_replaces_previous_library(tmp_path: Path) -> None:
    """A new upload batch should remove old PDFs and rebuild from scratch."""

    raw_dir = tmp_path / "raw"
    index_dir = tmp_path / "index"
    raw_dir.mkdir()
    index_dir.mkdir()
    settings = Settings(
        _env_file=None,
        raw_pdf_dir=raw_dir,
        index_dir=index_dir,
        database_path=tmp_path / "rag.db",
        max_upload_size_mb=50,
        use_llm_gate=False,
    )
    llm = FakeLLM()
    pipeline = RAGPipeline(
        FakeEmbedder(),
        FAISSVectorStore(),
        llm,
        top_k=4,
        index_dir=index_dir,
        settings=settings,
    )
    application = create_app(settings=settings, pipeline=pipeline)

    first_pdf = tmp_path / "first.pdf"
    first_bytes = fitz.open()
    first_page = first_bytes.new_page()
    first_page.insert_text((72, 72), "Minimum attendance requirement is 75%.")
    first_bytes.save(first_pdf)
    first_bytes.close()
    first_content = first_pdf.read_bytes()

    second_pdf = tmp_path / "second.pdf"
    second_bytes = fitz.open()
    second_page = second_bytes.new_page()
    second_page.insert_text((72, 72), "The refund deadline is 30 days.")
    second_bytes.save(second_pdf)
    second_bytes.close()
    second_content = second_pdf.read_bytes()

    with TestClient(application) as client:
        first = client.post(
            "/upload",
            files={"files": ("first.pdf", first_content, "application/pdf")},
        )
        assert first.status_code == 200
        assert first.json()["files"][0]["status"] == "uploaded"

        second = client.post(
            "/upload",
            files={"files": ("second.pdf", second_content, "application/pdf")},
        )
        assert second.status_code == 200
        assert second.json()["files"][0]["status"] == "uploaded"

        documents = client.get("/documents").json()["documents"]
        assert [item["doc_name"] for item in documents] == ["second.pdf"]
        assert sorted(path.name for path in raw_dir.glob("*.pdf")) == [
            "second.pdf"
        ]
        assert pipeline.vector_store.chunks
        assert all(
            chunk.doc_name == "second.pdf"
            for chunk in pipeline.vector_store.chunks
        )


def test_api_empty_question_and_no_relevant_documents(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        raw_pdf_dir=tmp_path / "raw",
        index_dir=tmp_path / "index",
        database_path=tmp_path / "rag.db",
        use_llm_gate=False,
    )
    settings.raw_pdf_dir.mkdir()
    settings.index_dir.mkdir()
    llm = FakeLLM()
    pipeline = RAGPipeline(
        FakeEmbedder(),
        FAISSVectorStore(),
        llm,
        top_k=4,
        index_dir=settings.index_dir,
        settings=settings,
    )
    application = create_app(settings=settings, pipeline=pipeline)

    with TestClient(application) as client:
        empty = client.post("/ask", json={"question": "   "})
        assert empty.status_code == 422

        answer = client.post("/ask", json={"question": "Unknown topic"})
        assert answer.status_code == 200
        assert answer.json()["answer"] == "Attendance is 75%."
        assert answer.json()["question"] == "Unknown topic"
        assert answer.json()["sources"] == []
        assert answer.json()["retrieved_chunks"] == []
        assert answer.json()["generation_path"] == "no_context"
        assert answer.json()["gate_best_score"] is None
        assert llm.calls == 1
        assert set(answer.json()) == {
            "question",
            "answer",
            "retrieved_chunks",
            "sources",
            "generation_path",
            "gate_best_score",
            "model_name",
            "latency_seconds",
        }

        not_found_decomposition = client.post(
            "/decompose",
            json={
                "answer": "I could not find this in the provided documents."
            },
        )
        assert not_found_decomposition.status_code == 200
        not_found_body = not_found_decomposition.json()
        assert not_found_body["claims"] == []
