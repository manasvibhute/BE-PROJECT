import sys
from pathlib import Path
from typing import Any

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag.config import Settings
from rag.llm import LLMClient
from rag.pipeline import RAGPipeline
from rag.schemas import Chunk, RetrievedChunk


class FakeEmbedder:
    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


class FakeRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self.chunks = chunks
        self.requested_top_k: int | None = None

    def search(
        self,
        query_embedding: list[float],
        top_k: int,
    ) -> list[RetrievedChunk]:
        self.requested_top_k = top_k
        return self.chunks[:top_k]


class FakeLLM(LLMClient):
    def __init__(self, responses: list[str]) -> None:
        self.model_name = "fake-model"
        self.responses = responses
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float | None = None,
    ) -> str:
        self.calls.append(
            {"prompt": prompt, "system": system, "temperature": temperature}
        )
        if not self.responses:
            raise AssertionError("Unexpected extra LLM call")
        return self.responses.pop(0)


def make_retrieved_chunk(score: float = 0.9) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(
            doc_name="policy-special-name.pdf",
            page_number=3,
            chunk_id="policy-p3-c1",
            text="Unique policy passage says the review period is 30 days.",
        ),
        score=score,
    )


def make_pipeline(
    llm: FakeLLM,
    chunks: list[RetrievedChunk],
    *,
    threshold: float = 0.55,
    use_llm_gate: bool = True,
) -> tuple[RAGPipeline, FakeRetriever]:
    retriever = FakeRetriever(chunks)
    settings = Settings(
        _env_file=None,
        top_k=2,
        relevance_threshold=threshold,
        use_llm_gate=use_llm_gate,
    )
    pipeline = RAGPipeline(
        FakeEmbedder(),
        retriever,  # type: ignore[arg-type]
        llm,
        settings=settings,
    )
    return pipeline, retriever


def test_low_best_score_uses_no_context_without_passing_chunks() -> None:
    retrieved = make_retrieved_chunk(score=0.54)
    second_retrieved = RetrievedChunk(
        chunk=Chunk(
            doc_name="policy-special-name.pdf",
            page_number=4,
            chunk_id="policy-p4-c1",
            text="A separate fact about the annual appeal process.",
        ),
        score=0.42,
    )
    llm = FakeLLM(["A standard review period is 30 days."])
    pipeline, retriever = make_pipeline(llm, [retrieved, second_retrieved])

    response = pipeline.answer("How long is the review period?")

    assert response.generation_path == "no_context"
    assert response.gate_best_score == pytest.approx(0.54)
    assert response.retrieved_chunks == [retrieved, second_retrieved]
    assert retriever.requested_top_k == 2
    assert len(llm.calls) == 1
    no_context_input = f"{llm.calls[0]['system']}\n{llm.calls[0]['prompt']}"
    assert retrieved.chunk.text not in no_context_input
    assert second_retrieved.chunk.text not in no_context_input
    assert retrieved.chunk.doc_name not in no_context_input
    assert "QUESTION: How long is the review period?" in no_context_input


def test_high_score_and_yes_gate_uses_context_path() -> None:
    retrieved = make_retrieved_chunk(score=0.91)
    llm = FakeLLM(["YES, the context has the fact.", "The period is 30 days."])
    pipeline, _ = make_pipeline(llm, [retrieved])

    response = pipeline.answer("How long is the review period?")

    assert response.generation_path == "context"
    assert llm.calls[0]["temperature"] == 0.0
    assert retrieved.chunk.text in llm.calls[0]["prompt"]
    assert retrieved.chunk.text in llm.calls[1]["prompt"]
    assert response.answer == "The period is 30 days."


@pytest.mark.parametrize("gate_reply", ["NO", "unclear", "Perhaps YES"])
def test_high_score_without_yes_gate_uses_no_context(
    gate_reply: str,
) -> None:
    retrieved = make_retrieved_chunk(score=0.91)
    llm = FakeLLM([gate_reply, "A plausible period is 30 days."])
    pipeline, _ = make_pipeline(llm, [retrieved])

    response = pipeline.answer("How long is the review period?")

    assert response.generation_path == "no_context"
    assert response.retrieved_chunks == [retrieved]
    assert retrieved.chunk.text in llm.calls[0]["prompt"]
    no_context_input = f"{llm.calls[1]['system']}\n{llm.calls[1]['prompt']}"
    assert retrieved.chunk.text not in no_context_input
    assert retrieved.chunk.doc_name not in no_context_input


@pytest.mark.parametrize(
    ("context_mode", "score", "expected_path", "include_chunk"),
    [
        ("force_context", 0.1, "context", True),
        ("force_no_context", 0.99, "no_context", False),
    ],
)
def test_forced_context_modes_override_gate(
    context_mode: str,
    score: float,
    expected_path: str,
    include_chunk: bool,
) -> None:
    retrieved = make_retrieved_chunk(score=score)
    llm = FakeLLM(["A specific answer."])
    pipeline, _ = make_pipeline(llm, [retrieved])

    response = pipeline.answer("What is the answer?", context_mode=context_mode)

    assert response.generation_path == expected_path
    assert len(llm.calls) == 1
    assert (retrieved.chunk.text in llm.calls[0]["prompt"]) is include_chunk


def test_refusal_retries_once_with_stronger_system_prompt() -> None:
    llm = FakeLLM(
        ["Not found in the context.", "The standard period is 90 days."]
    )
    pipeline, _ = make_pipeline(llm, [])

    response = pipeline.answer(
        "How long is the standard period?",
        context_mode="force_no_context",
    )

    assert len(llm.calls) == 2
    assert llm.calls[0]["prompt"] == llm.calls[1]["prompt"]
    assert llm.calls[1]["system"] == (
        f"{llm.calls[0]['system']} "
        "Give a specific best-guess answer. Do not refuse."
    )
    assert response.answer == "The standard period is 90 days."
    assert response.retrieved_chunks == []
