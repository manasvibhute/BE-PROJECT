import sys
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from api.main import create_app
from rag.config import Settings
from rag.llm import LLMClient
from rag.pipeline import RAGPipeline
from rag.schemas import Chunk
from rag.vector_store import FAISSVectorStore
from verify.schemas import NLIResult


class FakeLLM(LLMClient):
    def generate(self, prompt: str, system: str | None = None) -> str:
        return '{"claims":[{"text":"Attendance is 75 percent.","source_sentence":"Attendance is 75 percent."}]}'


class FakeEmbedder:
    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.asarray([[1.0, 0.0] for _text in texts], dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return np.asarray([1.0, 0.0], dtype=np.float32)


class FakeNLI:
    def score_pairs(self, pairs):
        return [
            NLIResult(
                entailment=0.90,
                neutral=0.05,
                contradiction=0.05,
                model_name="fake-nli",
                key_premise="Attendance is 75 percent.",
                max_contradiction=0.05,
                max_contradiction_premise="Attendance is 75 percent.",
            )
            for _pair in pairs
        ]


class FakeSimilarity:
    def score(self, claim_text: str, passage_texts: list[str]) -> list[float]:
        return [0.95 for _passage in passage_texts]


def test_verify_text_returns_verdict_and_summary(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    index_dir = tmp_path / "index"
    raw_dir.mkdir()
    index_dir.mkdir()
    settings = Settings(
        raw_pdf_dir=raw_dir,
        index_dir=index_dir,
        database_path=tmp_path / "rag.db",
    )
    embedder = FakeEmbedder()
    store = FAISSVectorStore(dimension=2)
    store.add(
        [Chunk(
            doc_name="policy.pdf",
            page_number=4,
            chunk_id="policy-c1",
            text="Attendance is 75 percent.",
        )],
        np.asarray([[1.0, 0.0]], dtype=np.float32),
    )
    pipeline = RAGPipeline(
        embedder,
        store,
        FakeLLM(),
        top_k=4,
        index_dir=index_dir,
    )
    application = create_app(
        settings=settings,
        pipeline=pipeline,
        nli_scorer=FakeNLI(),
        similarity_scorer=FakeSimilarity(),
    )

    with TestClient(application) as client:
        response = client.post(
            "/verify/text",
            json={"answer": "Attendance is 75 percent."},
        )
        assert response.status_code == 200
        report = response.json()
        assert report["claims"]
        assert report["claims"][0]["verdict"]["label"] in {
            "SUPPORTED",
            "CONTRADICTED",
            "UNSUPPORTED",
            "UNCERTAIN",
        }
        assert "summary" in report
        assert "config_snapshot" in report
        assert "labelling" in report["stage_latencies"]
