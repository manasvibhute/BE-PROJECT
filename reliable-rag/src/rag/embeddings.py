import logging
from abc import ABC, abstractmethod

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from .config import Settings


logger = logging.getLogger(__name__)


class Embedder(ABC):
    """Abstract interface for document and query embeddings."""

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Embed a list of document texts."""

        raise NotImplementedError

    @abstractmethod
    def embed_query(self, text: str) -> np.ndarray:
        """Embed one query text."""

        raise NotImplementedError


class SentenceTransformerEmbedder(Embedder):
    """SentenceTransformer implementation of the embedding interface."""

    def __init__(
        self,
        model_name: str | None = None,
        batch_size: int | None = None,
        device: str | None = None,
        query_instruction: str | None = None,
    ) -> None:
        """Initialize the embedder and select an execution device."""

        settings = Settings()
        self.model_name = model_name or settings.embedding_model_name
        self.batch_size = batch_size if batch_size is not None else settings.embedding_batch_size
        if query_instruction is not None:
            self.query_instruction = query_instruction
        elif "bge" in self.model_name.lower():
            self.query_instruction = settings.bge_query_instruction
        else:
            self.query_instruction = ""
        if self.batch_size <= 0:
            raise ValueError("embedding batch size must be greater than zero")

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.model = SentenceTransformer(self.model_name, device=self.device)
        dimension = self.model.get_sentence_embedding_dimension()
        logger.info(
            "Loaded embedding model %s on %s with dimension %d",
            self.model_name,
            self.device,
            dimension,
        )

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Embed document texts without adding a query instruction."""

        if not texts:
            return np.empty((0, self.embedding_dimension), dtype=np.float32)
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        """Embed one query, adding the BGE instruction when configured."""

        instruction = self.query_instruction if self.query_instruction else ""
        prepared_text = f"{instruction}{text}"
        embedding = self.model.encode(
            [prepared_text],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(embedding, dtype=np.float32)

    @property
    def embedding_dimension(self) -> int:
        """Return the embedding vector dimension."""

        dimension = self.model.get_sentence_embedding_dimension()
        if dimension is None:
            raise RuntimeError("Embedding model did not report a vector dimension")
        return dimension