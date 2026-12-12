import sys
from pathlib import Path

import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag.llm import LLMClient, OllamaClient, strip_thinking
from rag.pipeline import NOT_FOUND_ANSWER, RAGPipeline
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
        self.last_prompt = ""

    def generate(self, prompt: str, system: str | None = None) -> str:
        self.calls += 1
        self.last_prompt = prompt
        return "Attendance is 75%."


def test_pipeline_prompt_sources_and_empty_index() -> None:
    llm = FakeLLM()
    store = FAISSVectorStore()
    chunk = Chunk(
        doc_name="policy.pdf",
        page_number=7,
        chunk_id="policy.pdf_p7_c1",
        text="Students need 75% attendance.",
    )
    store.add([chunk], np.array([[1.0, 0.0]], dtype=np.float32))
    pipeline = RAGPipeline(FakeEmbedder(), store, llm, top_k=1)

    response = pipeline.answer("What attendance is required?")

    assert "Students need 75% attendance." in llm.last_prompt
    assert "Answer ONLY" in llm.last_prompt
    assert "I could not find this in the provided documents." in llm.last_prompt
    assert response.answer == "Attendance is 75%."
    assert response.model_name == "fake-model"
    assert response.top_k == 1
    assert response.retrieved_chunks[0].chunk.page_number == 7
    assert response.retrieved_chunks[0].chunk.doc_name == "policy.pdf"
    assert response.retrieved_chunks[0].chunk.chunk_id == "policy.pdf_p7_c1"
    assert response.latency_seconds >= 0

    empty_llm = FakeLLM()
    empty_pipeline = RAGPipeline(
        FakeEmbedder(),
        FAISSVectorStore(),
        empty_llm,
    )
    empty_response = empty_pipeline.answer("Missing topic")

    assert empty_response.answer == NOT_FOUND_ANSWER
    assert empty_response.retrieved_chunks == []
    assert empty_llm.calls == 0


def test_strip_thinking_blocks() -> None:
    output = "<think>Private reasoning</think>\nThe answer is 75%."

    assert strip_thinking(output) == "The answer is 75%."


@pytest.mark.slow
def test_real_ollama_answers_tiny_75_percent_context() -> None:
    client = OllamaClient()
    prompt = (
        "Answer ONLY from this context: "
        "The minimum attendance requirement is 75%. "
        "Question: What is the minimum attendance requirement?"
    )

    answer = client.generate(prompt)

    assert "75%" in answer
