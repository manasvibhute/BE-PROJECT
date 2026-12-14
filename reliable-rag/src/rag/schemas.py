from typing import Literal

from pydantic import BaseModel, Field


class DocumentPage(BaseModel):
    """One parsed page from a source document."""

    doc_name: str
    page_number: int = Field(ge=1)
    text: str


class PageRecord(BaseModel):
    """A raw page record extracted from a PDF document."""

    doc_name: str
    page_number: int = Field(ge=1)
    raw_text: str


class Chunk(BaseModel):
    """A text chunk with source metadata."""

    doc_name: str
    page_number: int = Field(ge=1)
    chunk_id: str
    text: str


class RetrievedChunk(BaseModel):
    """A chunk returned by retrieval with a similarity score."""

    chunk: Chunk
    score: float


class QueryResponse(BaseModel):
    """The answer, retrieval results, and answer-generation diagnostics."""

    question: str
    answer: str
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    # Debug/evaluation metadata only; verification layers must never read these.
    generation_path: Literal["context", "no_context"]
    gate_best_score: float | None
    model_name: str
    top_k: int
    latency_seconds: float
