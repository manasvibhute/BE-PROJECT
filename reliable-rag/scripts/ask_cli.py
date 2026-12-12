import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag.config import Settings
from rag.embeddings import SentenceTransformerEmbedder
from rag.llm import OllamaClient
from rag.pipeline import RAGPipeline
from rag.vector_store import FAISSVectorStore


def main() -> None:
    """Run an interactive question loop against the configured RAG index."""

    settings = Settings()
    embedder = SentenceTransformerEmbedder()
    llm = OllamaClient()

    index_path = settings.index_dir / "index.faiss"
    if index_path.is_file():
        store = FAISSVectorStore.load(settings.index_dir)
        print("Loaded existing index.")
    else:
        store = FAISSVectorStore()
        pipeline = RAGPipeline(embedder, store, llm)
        chunk_count = pipeline.build_index(settings.raw_pdf_dir)
        print(f"Built index with {chunk_count} chunks.")

    pipeline = RAGPipeline(embedder, store, llm)
    print("Ask questions. Type 'exit' or 'quit' to stop.")
    while True:
        question = input("\nQuestion: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        response = pipeline.answer(question)
        print(f"\nAnswer: {response.answer}")
        print("Sources:")
        if not response.retrieved_chunks:
            print("  None")
            continue
        for retrieved in response.retrieved_chunks:
            chunk = retrieved.chunk
            print(
                f"  - {chunk.doc_name}, page {chunk.page_number}, "
                f"{chunk.chunk_id} (score={retrieved.score:.4f})"
            )


if __name__ == "__main__":
    main()
