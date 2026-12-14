import hashlib
import logging
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, Literal

import fitz
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag import database
from rag.chunking import chunk_pages
from rag.config import Settings
from rag.embeddings import SentenceTransformerEmbedder
from rag.ingestion import load_pdf
from rag.llm import OllamaClient
from rag.pipeline import RAGPipeline
from rag.preprocessing import clean_pages
from rag.vector_store import FAISSVectorStore
from verify.claim_decomposer import ClaimDecomposer
from verify.evidence_retriever import EvidenceRetriever
from verify.nli_scorer import TransformersNLIScorer
from verify.schemas import NLISummary
from verify.similarity_scorer import SimilarityScorer
from verify.labeller import label_claim, summarise
from verify.config import EvidenceSettings


logger = logging.getLogger(__name__)


class AskRequest(BaseModel):
    """Request body for the grounded question endpoint."""

    question: str = Field(min_length=1)
    top_k: int | None = Field(default=None, ge=1)
    context_mode: Literal["auto", "force_context", "force_no_context"] = "auto"


class DecomposeRequest(BaseModel):
    """Request body for answer claim decomposition."""

    answer: str = Field(min_length=1)
    original_chunk_ids: list[str] | None = None


class VerifyTextRequest(BaseModel):
    """Request body for checking a statement without generation."""

    answer: str = Field(min_length=1)
    question: str | None = None


def create_app(
    settings: Settings | None = None,
    pipeline: RAGPipeline | None = None,
    nli_scorer: object | None = None,
    similarity_scorer: object | None = None,
) -> FastAPI:
    """Create the FastAPI application with optional injected dependencies."""

    resolved_settings = settings or Settings()
    resolved_settings.database_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_settings.raw_pdf_dir.mkdir(parents=True, exist_ok=True)
    resolved_settings.index_dir.mkdir(parents=True, exist_ok=True)
    database.init_db(resolved_settings.database_path)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        """Initialize the pipeline once for the application lifetime."""

        if pipeline is None:
            embedder = SentenceTransformerEmbedder()
            llm = OllamaClient()
            store = FAISSVectorStore()
            application.state.pipeline = RAGPipeline(
                embedder,
                store,
                llm,
                top_k=resolved_settings.top_k,
                index_dir=resolved_settings.index_dir,
                settings=resolved_settings,
            )
            application.state.claim_decomposer = ClaimDecomposer(llm)
            application.state.evidence_retriever = EvidenceRetriever(
                embedder,
                store,
            )
            application.state.nli_scorer = (
                nli_scorer
                if nli_scorer is not None
                else TransformersNLIScorer()
            )
            application.state.similarity_scorer = (
                similarity_scorer
                if similarity_scorer is not None
                else SimilarityScorer(embedder)
            )
            if (resolved_settings.index_dir / "index.faiss").is_file():
                application.state.pipeline.vector_store = FAISSVectorStore.load(
                    resolved_settings.index_dir
                )
                application.state.evidence_retriever.vector_store = (
                    application.state.pipeline.vector_store
                )
        else:
            application.state.pipeline = pipeline
            llm_client = getattr(pipeline, "llm_client", None)
            application.state.claim_decomposer = (
                ClaimDecomposer(llm_client)
                if llm_client is not None
                else None
            )
            embedder = getattr(pipeline, "embedder", None)
            vector_store = getattr(pipeline, "vector_store", None)
            application.state.evidence_retriever = (
                EvidenceRetriever(embedder, vector_store)
                if embedder is not None and vector_store is not None
                else None
            )
            application.state.nli_scorer = (
                nli_scorer
                if nli_scorer is not None
                else None
            )
            application.state.similarity_scorer = (
                similarity_scorer
                if similarity_scorer is not None
                else (
                    SimilarityScorer(embedder)
                    if embedder is not None
                    else None
                )
            )
        yield

    application = FastAPI(title="Reliable RAG", lifespan=lifespan)
    application.state.settings = resolved_settings
    application.state.database_path = resolved_settings.database_path
    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/health")
    def health() -> dict[str, str]:
        """Return the API health status."""

        return {"status": "ok"}

    @application.post("/decompose")
    def decompose(request: DecomposeRequest) -> dict[str, object]:
        """Split an answer into atomic factual claims."""

        decomposer: ClaimDecomposer | None = application.state.claim_decomposer
        if decomposer is None:
            raise HTTPException(
                status_code=503,
                detail="Claim decomposition model is unavailable.",
            )
        decomposition_started = time.perf_counter()
        try:
            result = decomposer.decompose(request.answer)
        except Exception as error:
            logger.exception("Claim decomposition failed")
            raise HTTPException(
                status_code=500,
                detail=f"Could not decompose answer: {error}",
            ) from error
        decomposition_latency = time.perf_counter() - decomposition_started

        evidence_retriever: EvidenceRetriever | None = (
            application.state.evidence_retriever
        )
        evidence_claims = []
        verdicts = []
        evidence_total_seconds = 0.0
        meaning_total_seconds = 0.0
        labelling_total_seconds = 0.0
        meaning_warnings = list(result.warnings)
        include_meaning_stage = (
            pipeline is None
            or nli_scorer is not None
            or similarity_scorer is not None
        )
        include_labelling_stage = include_meaning_stage
        for claim in result.claims:
            evidence_items = []
            if evidence_retriever is not None:
                evidence_started = time.perf_counter()
                evidence_items = evidence_retriever.retrieve(
                    claim.text,
                    request.original_chunk_ids or [],
                )
                evidence_total_seconds += time.perf_counter() - evidence_started
                duplicates_removed = evidence_retriever.duplicates_removed
            else:
                duplicates_removed = 0
            retrieval_confidence = (
                evidence_items[0].score
                if evidence_items
                else None
            )
            nli_summary = None
            if evidence_items:
                meaning_started = time.perf_counter()
                meaning_scorer = application.state.nli_scorer
                meaning_similarity_scorer = application.state.similarity_scorer
                pairs = [
                    (item.text, claim.text)
                    for item in evidence_items
                ]
                if meaning_scorer is None:
                    nli_results = []
                else:
                    try:
                        nli_results = []
                        for item in evidence_items:
                            if hasattr(meaning_scorer, "score_passage"):
                                nli_results.append(
                                    meaning_scorer.score_passage(
                                        item.text,
                                        claim.text,
                                    )
                                )
                            else:
                                nli_results.extend(
                                    meaning_scorer.score_pairs(
                                        [(item.text, claim.text)]
                                    )
                                )
                    except Exception as error:
                        logger.warning("Meaning check unavailable: %s", error)
                        nli_results = []
                        meaning_warnings.append(
                            f"Meaning check unavailable: {error}"
                        )

                try:
                    similarities = (
                        meaning_similarity_scorer.score(
                            claim.text,
                            [item.text for item in evidence_items],
                        )
                        if meaning_similarity_scorer is not None
                        else []
                    )
                except Exception as error:
                    logger.warning("Similarity check unavailable: %s", error)
                    similarities = []

                enriched_items = []
                for index, item in enumerate(evidence_items):
                    nli_result = (
                        nli_results[index]
                        if index < len(nli_results)
                        else None
                    )
                    semantic_similarity = (
                        similarities[index]
                        if index < len(similarities)
                        else None
                    )
                    enriched_items.append(
                        item.model_copy(
                            update={
                                "nli": nli_result,
                                "semantic_similarity": semantic_similarity,
                            }
                        )
                    )
                evidence_items = enriched_items

                if nli_results:
                    best_support = max(
                        zip(evidence_items, nli_results),
                        key=lambda pair: pair[1].entailment,
                    )
                    strongest_contradiction = max(
                        zip(evidence_items, nli_results),
                        key=lambda pair: pair[1].contradiction,
                    )
                    nli_summary = NLISummary(
                        best_support_evidence_id=best_support[0].evidence_id,
                        best_support_probability=(
                            best_support[1].entailment
                        ),
                        strongest_contradiction_evidence_id=(
                            strongest_contradiction[0].evidence_id
                        ),
                        strongest_contradiction_probability=(
                            strongest_contradiction[1].contradiction
                        ),
                    )
                meaning_total_seconds += time.perf_counter() - meaning_started
            labelling_started = time.perf_counter()
            labelling_settings = EvidenceSettings()
            verdict = label_claim(
                claim.text,
                evidence_items,
                labelling_settings,
            )
            labelling_total_seconds += time.perf_counter() - labelling_started
            verdict.claim_id = claim.claim_id
            verdicts.append(verdict)
            evidence_claims.append(
                claim.model_copy(
                    update={
                        "evidence": evidence_items,
                        "retrieval_confidence": retrieval_confidence,
                        "duplicates_removed": duplicates_removed,
                        "nli_summary": nli_summary,
                        "verdict": verdict,
                    }
                ).model_dump()
            )
        evidence_latency = evidence_total_seconds
        meaning_latency = meaning_total_seconds
        labelling_latency = labelling_total_seconds
        labelling_summary = summarise(verdicts)
        labelling_settings = EvidenceSettings()
        config_snapshot = {
            "nli_model_name": labelling_settings.nli_model_name,
            "evidence_top_k": labelling_settings.evidence_top_k,
            "evidence_candidate_k": labelling_settings.evidence_candidate_k,
            "evidence_dedup_overlap": labelling_settings.evidence_dedup_overlap,
            "label_support_threshold": labelling_settings.label_support_threshold,
            "label_contradiction_threshold": labelling_settings.label_contradiction_threshold,
            "label_low_support_threshold": labelling_settings.label_low_support_threshold,
            "weights": {
                "w_entailment": labelling_settings.w_entailment,
                "w_similarity": labelling_settings.w_similarity,
                "w_retrieval": labelling_settings.w_retrieval,
                "w_contradiction": labelling_settings.w_contradiction,
            },
        }

        return {
            "original_answer": result.original_answer,
            "claims": evidence_claims,
            "method": result.method,
            "warnings": meaning_warnings,
            "ignored_references": result.ignored_references,
            "stages_completed": (
                [
                "decomposition",
                "evidence_retrieval",
                ]
                + (
                    ["meaning_check"]
                    if include_meaning_stage
                    else []
                )
                + (
                    ["labelling"]
                    if include_labelling_stage
                    else []
                )
            ),
            "stage_latencies": {
                "decomposition": decomposition_latency,
                "evidence_retrieval": evidence_latency,
                **(
                    {"meaning_check": meaning_latency}
                    if include_meaning_stage
                    else {}
                ),
                **(
                    {"labelling": labelling_latency}
                    if include_labelling_stage
                    else {}
                ),
            },
            "summary": labelling_summary,
            "config_snapshot": config_snapshot,
        }

    @application.post("/verify/text")
    def verify_text(request: VerifyTextRequest) -> dict[str, object]:
        """Decompose and verify a user-provided answer without generation."""

        if not request.answer.strip():
            raise HTTPException(
                status_code=422,
                detail="Answer cannot be empty",
            )
        return decompose(
            DecomposeRequest(
                answer=request.answer,
                original_chunk_ids=None,
            )
        )

    @application.post("/upload")
    def upload(files: list[UploadFile] = File(...)) -> dict[str, object]:
        """Upload, validate, deduplicate, and index PDF files."""

        results: list[dict[str, object]] = []
        prepared_files: list[
            tuple[str, bytes, str, int, int]
        ] = []
        for upload in files:
            filename = Path(upload.filename or "unnamed.pdf").name
            status: dict[str, object] = {"filename": filename}
            if upload.content_type != "application/pdf":
                status.update(status="error", error="Only PDF files are accepted")
                results.append(status)
                continue

            content = upload.file.read()
            max_bytes = resolved_settings.max_upload_size_mb * 1024 * 1024
            if len(content) > max_bytes:
                status.update(
                    status="error",
                    error=f"PDF exceeds {resolved_settings.max_upload_size_mb} MB",
                )
                results.append(status)
                continue

            file_hash = hashlib.sha256(content).hexdigest()
            try:
                document = fitz.open(stream=content, filetype="pdf")
                if document.is_encrypted:
                    document.close()
                    raise ValueError("encrypted PDF")
                page_count = document.page_count
                document.close()
                if page_count == 0:
                    raise ValueError("PDF contains no pages")
                destination = resolved_settings.raw_pdf_dir / filename
                destination.write_bytes(content)
                try:
                    loaded_pages = load_pdf(destination)
                    cleaned_pages = clean_pages(loaded_pages)
                    document_chunks = chunk_pages(cleaned_pages)
                finally:
                    destination.unlink(missing_ok=True)
            except Exception as error:
                status.update(
                    status="error",
                    error=f"Unreadable PDF: {error}",
                )
                results.append(status)
                continue

            prepared_files.append(
                (
                    filename,
                    content,
                    file_hash,
                    page_count,
                    len(document_chunks),
                )
            )
            results.append(status)

        if not prepared_files:
            return {"files": results}

        for old_document in database.list_documents(
            resolved_settings.database_path
        ):
            database.delete_document(
                resolved_settings.database_path,
                old_document["id"],
            )

        for old_pdf in resolved_settings.raw_pdf_dir.glob("*.pdf"):
            old_pdf.unlink(missing_ok=True)

        pipeline_instance: RAGPipeline = application.state.pipeline
        pipeline_instance.vector_store = FAISSVectorStore()

        for filename, content, file_hash, page_count, chunk_count in prepared_files:
            status = next(
                item for item in results
                if item["filename"] == filename
            )
            destination = resolved_settings.raw_pdf_dir / filename
            destination.write_bytes(content)
            record = database.add_document(
                resolved_settings.database_path,
                filename,
                file_hash,
                page_count,
                chunk_count,
                "indexed",
            )
            status.update(status="uploaded", document=record)

        try:
            pipeline_instance.build_index(resolved_settings.raw_pdf_dir)
            evidence_retriever = application.state.evidence_retriever
            if evidence_retriever is not None:
                evidence_retriever.vector_store = pipeline_instance.vector_store
        except RuntimeError as error:
            for status in results:
                if status.get("status") != "uploaded":
                    continue
                status.update(status="error", error=str(error))
        except Exception as error:
            logger.exception("Replacing and indexing uploaded PDFs failed")
            for status in results:
                if status.get("status") != "uploaded":
                    continue
                status.update(status="error", error=f"Indexing failed: {error}")

        return {"files": results}

    @application.post("/ask")
    def ask(request: AskRequest) -> dict[str, object]:
        """Answer a question and log the retrieval result."""

        question = request.question.strip()
        if not question:
            raise HTTPException(status_code=422, detail="Question cannot be empty")

        pipeline_instance: RAGPipeline = application.state.pipeline
        previous_top_k = pipeline_instance.top_k
        if request.top_k is not None:
            pipeline_instance.top_k = request.top_k
        try:
            response = pipeline_instance.answer(
                question,
                context_mode=request.context_mode,
            )
        except RuntimeError as error:
            raise HTTPException(
                status_code=503,
                detail=f"Ollama unavailable: {error}",
            ) from error
        except Exception as error:
            logger.exception("Question answering failed")
            raise HTTPException(
                status_code=500,
                detail=f"Could not answer question: {error}",
            ) from error
        finally:
            pipeline_instance.top_k = previous_top_k

        sources = [
            {
                "doc_name": item.chunk.doc_name,
                "page_number": item.chunk.page_number,
                "chunk_id": item.chunk.chunk_id,
                "score": item.score,
            }
            for item in response.retrieved_chunks
        ]
        retrieved_chunks = [
            {
                "doc_name": item.chunk.doc_name,
                "page_number": item.chunk.page_number,
                "chunk_id": item.chunk.chunk_id,
                "text": item.chunk.text,
                "score": item.score,
            }
            for item in response.retrieved_chunks
        ]
        database.log_query(
            resolved_settings.database_path,
            question,
            response.answer,
            response.model_name,
            response.top_k,
            response.latency_seconds,
            sources,
        )
        return {
            "question": response.question,
            "answer": response.answer,
            "retrieved_chunks": retrieved_chunks,
            "sources": sources,
            "generation_path": response.generation_path,
            "gate_best_score": response.gate_best_score,
            "model_name": response.model_name,
            "latency_seconds": response.latency_seconds,
        }

    @application.get("/documents")
    def get_documents() -> dict[str, object]:
        """List uploaded documents."""

        return {"documents": database.list_documents(resolved_settings.database_path)}

    @application.delete("/documents/{document_id}")
    def delete_document(document_id: int) -> dict[str, object]:
        """Delete a document record and rebuild the remaining index."""

        record = database.delete_document(
            resolved_settings.database_path,
            document_id,
        )
        if record is None:
            raise HTTPException(status_code=404, detail="Document not found")

        pdf_path = resolved_settings.raw_pdf_dir / str(record["doc_name"])
        if pdf_path.is_file():
            pdf_path.unlink()

        pipeline_instance: RAGPipeline = application.state.pipeline
        pipeline_instance.vector_store = FAISSVectorStore()
        pipeline_instance.build_index(resolved_settings.raw_pdf_dir)
        return {"deleted": record}

    return application


app = create_app()
