import argparse
import logging
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag.embeddings import SentenceTransformerEmbedder
from rag.llm import OllamaClient
from rag.pipeline import RAGPipeline
from rag.vector_store import FAISSVectorStore
from verify.claim_decomposer import ClaimDecomposer
from verify.evidence_retriever import EvidenceRetriever


def parse_args() -> argparse.Namespace:
    """Parse the question used for retrieval and evidence search."""

    parser = argparse.ArgumentParser(
        description="Retrieve evidence for claims in a grounded answer."
    )
    parser.add_argument("question", help="Question to answer")
    return parser.parse_args()


def main() -> None:
    """Run the existing pipeline, decomposition, and evidence retrieval."""

    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    embedder = SentenceTransformerEmbedder()
    llm = OllamaClient()
    pipeline = RAGPipeline(embedder, FAISSVectorStore(), llm)
    index_dir = PROJECT_ROOT / "data" / "index"
    if (index_dir / "index.faiss").is_file():
        pipeline.vector_store = FAISSVectorStore.load(index_dir)

    response = pipeline.answer(args.question)
    decompose = ClaimDecomposer(llm).decompose(response.answer)
    original_ids = [
        item.chunk.chunk_id
        for item in response.retrieved_chunks
    ]
    evidence_retriever = EvidenceRetriever(
        embedder,
        pipeline.vector_store,
    )

    print(response.answer)
    for claim in decompose.claims:
        evidence = evidence_retriever.retrieve(claim.text, original_ids)
        print(f"{claim.claim_id}: {claim.text}")
        if not evidence:
            print("  No matching passage found")
        for item in evidence:
            preview = item.text[:150].replace("\n", " ")
            print(
                f"  {item.evidence_id}: {item.doc_name}, "
                f"page {item.page_number}, score={item.score:.3f}, {preview}"
            )


if __name__ == "__main__":
    main()