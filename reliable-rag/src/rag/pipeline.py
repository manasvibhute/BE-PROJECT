import logging
import time
from pathlib import Path

from .chunking import chunk_pages
from .config import Settings
from .embeddings import Embedder
from .ingestion import load_pdfs
from .llm import LLMClient
from .preprocessing import clean_pages
from .schemas import QueryResponse
from .vector_store import FAISSVectorStore


logger = logging.getLogger(__name__)

NOT_FOUND_ANSWER = "I could not find this in the provided documents."

GROUNDED_PROMPT = """You are a grounded document answer assistant.

Answer ONLY from the numbered context passages below.
Do not use outside knowledge.
If the context does not contain the answer, respond exactly:
"I could not find this in the provided documents."

Use the context faithfully, preserve important numbers and percentages, and
cite the relevant passage number in your answer.

Question:
{question}

Numbered context passages:
{context}
"""


class RAGPipeline:
    """Baseline retrieval-augmented generation pipeline."""

    def __init__(
        self,
        embedder: Embedder,
        vector_store: FAISSVectorStore,
        llm_client: LLMClient,
        top_k: int | None = None,
        index_dir: str | Path | None = None,
    ) -> None:
        """Initialize pipeline dependencies and retrieval settings."""

        settings = Settings()
        self.embedder = embedder
        self.vector_store = vector_store
        self.llm_client = llm_client
        self.top_k = top_k if top_k is not None else settings.top_k
        self.index_dir = (
            Path(index_dir) if index_dir is not None else settings.index_dir
        )
        if self.top_k <= 0:
            raise ValueError("top_k must be greater than zero")

    def build_index(self, pdf_folder: str | Path) -> int:
        """Ingest, preprocess, chunk, embed, and persist a PDF folder."""

        pages = load_pdfs(pdf_folder)
        cleaned_pages = clean_pages(pages)
        chunks = chunk_pages(cleaned_pages)
        if not chunks:
            logger.warning("No chunks generated from PDF folder: %s", pdf_folder)
            return 0

        embeddings = self.embedder.embed_documents([chunk.text for chunk in chunks])
        self.vector_store.add(chunks, embeddings)
        self.vector_store.save(self.index_dir)
        logger.info("Built index with %d chunks from %s", len(chunks), pdf_folder)
        return len(chunks)

    def answer(self, question: str) -> QueryResponse:
        """Retrieve grounded passages and answer a question."""

        started = time.perf_counter()
        query_embedding = self.embedder.embed_query(question)
        retrieved = self.vector_store.search(query_embedding, self.top_k)
        if not retrieved:
            return QueryResponse(
                answer=NOT_FOUND_ANSWER,
                retrieved_chunks=[],
                model_name=getattr(self.llm_client, "model_name", "unknown"),
                top_k=self.top_k,
                latency_seconds=time.perf_counter() - started,
            )

        context_lines = [
            f"{index}. {item.chunk.text}"
            for index, item in enumerate(retrieved, start=1)
        ]
        prompt = GROUNDED_PROMPT.format(
            question=question,
            context="\n\n".join(context_lines),
        )
        answer = self.llm_client.generate(prompt)
        return QueryResponse(
            answer=answer,
            retrieved_chunks=retrieved,
            model_name=getattr(self.llm_client, "model_name", "unknown"),
            top_k=self.top_k,
            latency_seconds=time.perf_counter() - started,
        )