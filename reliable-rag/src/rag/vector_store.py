import json
import logging
from pathlib import Path

import faiss
import numpy as np

from .schemas import Chunk, RetrievedChunk


logger = logging.getLogger(__name__)


class FAISSVectorStore:
    """In-memory FAISS IndexFlatIP store with persisted chunk metadata."""

    def __init__(self, dimension: int | None = None) -> None:
        """Create an empty cosine-similarity vector store."""

        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension) if dimension is not None else None
        self.chunks: list[Chunk] = []

    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        """Add chunks and embeddings while preserving row alignment."""

        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.ndim != 2:
            raise ValueError("Embeddings must be a two-dimensional float array")
        if len(chunks) != vectors.shape[0]:
            raise ValueError(
                "Chunk count and embedding row count must match: "
                f"{len(chunks)} chunks, {vectors.shape[0]} embeddings"
            )
        if vectors.shape[0] == 0:
            logger.info("No embeddings supplied; index remains unchanged")
            return

        if self.dimension is None:
            self.dimension = vectors.shape[1]
            self.index = faiss.IndexFlatIP(self.dimension)
        if vectors.shape[1] != self.dimension:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.dimension}, "
                f"received {vectors.shape[1]}"
            )

        faiss.normalize_L2(vectors)
        if not np.isfinite(vectors).all():
            raise ValueError("Embeddings contain NaN or infinite values")
        self.index.add(vectors)
        self.chunks.extend(chunks)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Search the index and return chunks with descending cosine scores."""

        if top_k <= 0:
            return []
        if self.index is None or self.index.ntotal == 0:
            return []

        query = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
        if query.shape[1] != self.dimension:
            raise ValueError(
                f"Query embedding dimension mismatch: expected {self.dimension}, "
                f"received {query.shape[1]}"
            )

        faiss.normalize_L2(query)
        requested = min(top_k, self.index.ntotal)
        scores, row_ids = self.index.search(query, requested)

        results: list[RetrievedChunk] = []
        for score, row_id in zip(scores[0].tolist(), row_ids[0].tolist()):
            if row_id < 0:
                continue
            results.append(
                RetrievedChunk(
                    chunk=self.chunks[row_id],
                    score=float(score),
                )
            )
        return results

    def save(self, path: str | Path) -> None:
        """Persist the FAISS index and chunk metadata row-aligned with it."""

        directory = Path(path)
        if directory.suffix:
            directory.mkdir(parents=True, exist_ok=True)
            index_path = directory
            metadata_path = directory.with_suffix(".json")
        else:
            directory.mkdir(parents=True, exist_ok=True)
            index_path = directory / "index.faiss"
            metadata_path = directory / "chunks.json"

        if self.index is None:
            if self.dimension is None:
                raise ValueError("Cannot save an index with no dimension")
            index = faiss.IndexFlatIP(self.dimension)
        else:
            index = self.index

        faiss.write_index(index, str(index_path))
        metadata = {
            "dimension": self.dimension,
            "chunks": [chunk.model_dump() for chunk in self.chunks],
        }
        metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info(
            "Saved %d chunks and %d-dimensional FAISS index to %s",
            len(self.chunks),
            self.dimension,
            directory,
        )

    @classmethod
    def load(cls, path: str | Path) -> "FAISSVectorStore":
        """Load a FAISS index and its aligned chunk metadata."""

        location = Path(path)
        if location.suffix:
            index_path = location
            metadata_path = location.with_suffix(".json")
        else:
            index_path = location / "index.faiss"
            metadata_path = location / "chunks.json"

        if not index_path.is_file():
            raise FileNotFoundError(f"FAISS index not found: {index_path}")
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Chunk metadata not found: {metadata_path}")

        try:
            index = faiss.read_index(str(index_path))
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            chunks = [Chunk.model_validate(item) for item in metadata["chunks"]]
            dimension = int(metadata["dimension"])
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid FAISS metadata: {error}") from error

        if len(chunks) != index.ntotal:
            raise ValueError(
                "Saved metadata and FAISS row count mismatch: "
                f"{len(chunks)} chunks, {index.ntotal} index rows"
            )

        store = cls(dimension=dimension)
        store.index = index
        store.chunks = chunks
        return store