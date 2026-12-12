import numpy as np

from rag.embeddings import Embedder


class SimilarityScorer:
    """Score claim-versus-passage cosine similarity."""

    def __init__(self, embedder: Embedder) -> None:
        """Initialize with the existing embedder interface."""

        self.embedder = embedder

    def score(
        self,
        claim_text: str,
        passage_texts: list[str],
    ) -> list[float]:
        """Embed the claim and passages symmetrically and return cosine scores."""

        claim = str(claim_text or "").strip()
        passages = [
            str(passage or "").strip()
            for passage in passage_texts
            if str(passage or "").strip()
        ]
        if not claim or not passages:
            return []

        embeddings = np.asarray(
            self.embedder.embed_documents([claim, *passages]),
            dtype=np.float32,
        )
        if embeddings.ndim != 2 or embeddings.shape[0] != len(passages) + 1:
            return []

        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        normalized = embeddings / norms
        claim_vector = normalized[0]
        passage_vectors = normalized[1:]
        scores = passage_vectors @ claim_vector
        return [float(score) for score in scores]
