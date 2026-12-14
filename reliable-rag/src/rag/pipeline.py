import logging
import time
from pathlib import Path
from typing import Literal

from .chunking import chunk_pages
from .config import (
    CONTEXT_SYSTEM_PROMPT,
    CONTEXT_USER_PROMPT,
    NO_CONTEXT_SYSTEM_PROMPT,
    NO_CONTEXT_USER_PROMPT,
    RELEVANCE_GATE_PROMPT,
    Settings,
)
from .embeddings import Embedder
from .ingestion import load_pdfs
from .llm import LLMClient
from .preprocessing import clean_pages
from .schemas import QueryResponse
from .vector_store import FAISSVectorStore


logger = logging.getLogger(__name__)


class RAGPipeline:
    """Baseline retrieval-augmented generation pipeline."""

    def __init__(
        self,
        embedder: Embedder,
        vector_store: FAISSVectorStore,
        llm_client: LLMClient,
        top_k: int | None = None,
        index_dir: str | Path | None = None,
        settings: Settings | None = None,
    ) -> None:
        """Initialize pipeline dependencies and retrieval settings."""

        resolved_settings = settings or Settings()
        self.embedder = embedder
        self.vector_store = vector_store
        self.llm_client = llm_client
        self.top_k = top_k if top_k is not None else resolved_settings.top_k
        self.index_dir = (
            Path(index_dir)
            if index_dir is not None
            else resolved_settings.index_dir
        )
        self.relevance_threshold = resolved_settings.relevance_threshold
        self.use_llm_gate = resolved_settings.use_llm_gate
        self.refusal_patterns = resolved_settings.refusal_patterns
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

    def answer(
        self,
        question: str,
        context_mode: Literal[
            "auto", "force_context", "force_no_context"
        ] = "auto",
    ) -> QueryResponse:
        """Retrieve passages, evaluate context relevance, and generate an answer."""

        started = time.perf_counter()
        model_name = getattr(self.llm_client, "model_name", "unknown")
        query_embedding = self.embedder.embed_query(question)
        retrieved = self.vector_store.search(query_embedding, self.top_k)
        context_lines = [
            f"{index}. {item.chunk.text}"
            for index, item in enumerate(retrieved, start=1)
        ]
        chunks = "\n\n".join(context_lines)

        best_score = max((item.score for item in retrieved), default=None)
        gate_one_passed = (
            best_score is not None and best_score >= self.relevance_threshold
        )
        gate_two_result = "SKIPPED"

        if context_mode == "force_context":
            context_relevant = True
            final_decision = "FORCED_CONTEXT"
        elif context_mode == "force_no_context":
            context_relevant = False
            final_decision = "FORCED_NO_CONTEXT"
        else:
            if not gate_one_passed:
                context_relevant = False
                gate_two_result = "SKIPPED_GATE1"
            elif self.use_llm_gate:
                gate_prompt = RELEVANCE_GATE_PROMPT.format(
                    question=question,
                    chunks=chunks,
                )
                gate_reply = self.llm_client.generate(
                    gate_prompt,
                    temperature=0.0,
                )
                gate_two_result = (
                    "YES" if gate_reply.strip().upper().startswith("YES") else "NO"
                )
                context_relevant = gate_two_result == "YES"
            else:
                context_relevant = True
                gate_two_result = "DISABLED"
            final_decision = (
                "RELEVANT" if context_relevant else "NOT_RELEVANT"
            )

        generation_path = "context" if context_relevant else "no_context"
        logger.info(
            "RAG query model=%s relevance_threshold=%.3f use_llm_gate=%s "
            "best_score=%s gate1=%s gate2=%s final_decision=%s "
            "generation_path=%s context_mode=%s",
            model_name,
            self.relevance_threshold,
            self.use_llm_gate,
            f"{best_score:.4f}" if best_score is not None else "None",
            "PASS" if gate_one_passed else "FAIL",
            gate_two_result,
            final_decision,
            generation_path,
            context_mode,
        )

        if context_relevant:
            system_prompt = CONTEXT_SYSTEM_PROMPT
            prompt = CONTEXT_USER_PROMPT.format(question=question, chunks=chunks)
        else:
            system_prompt = NO_CONTEXT_SYSTEM_PROMPT
            prompt = NO_CONTEXT_USER_PROMPT.format(question=question)

        answer = self.llm_client.generate(
            prompt,
            system=system_prompt,
            temperature=0.0,
        )
        if self._is_refusal(answer):
            retry_system_prompt = (
                f"{system_prompt} Give a specific best-guess answer. Do not refuse."
            )
            answer = self.llm_client.generate(
                prompt,
                system=retry_system_prompt,
                temperature=0.0,
            )
            if self._is_refusal(answer):
                logger.warning(
                    "LLM answer still matches refusal patterns after one retry "
                    "(generation_path=%s model=%s)",
                    generation_path,
                    model_name,
                )

        return QueryResponse(
            question=question,
            answer=answer,
            retrieved_chunks=retrieved,
            generation_path=generation_path,
            gate_best_score=best_score,
            model_name=model_name,
            top_k=self.top_k,
            latency_seconds=time.perf_counter() - started,
        )

    def _is_refusal(self, answer: str) -> bool:
        """Return whether generated text contains a configured refusal phrase."""

        normalized_answer = answer.casefold()
        return any(
            pattern.casefold() in normalized_answer
            for pattern in self.refusal_patterns
            if pattern
        )
