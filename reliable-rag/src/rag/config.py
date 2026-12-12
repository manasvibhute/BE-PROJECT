from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application settings loaded from environment variables or a .env file."""

    embedding_model_name: str = "BAAI/bge-small-en-v1.5"
    embedding_batch_size: int = 32
    bge_query_instruction: str = "Represent this sentence for searching relevant passages: "
    chunk_size: int = 500
    chunk_overlap: int = 100
    top_k: int = 4
    ollama_base_url: str = "http://localhost:11434"
    llm_model_name: str = "qwen3:4b"
    llm_temperature: float = 0.0
    llm_timeout_seconds: float = 120.0
    llm_seed: int = 0
    llm_num_ctx: int = 4096
    raw_pdf_dir: Path = PROJECT_ROOT / "data" / "raw_pdfs"
    index_dir: Path = PROJECT_ROOT / "data" / "index"
    database_path: Path = PROJECT_ROOT / "data" / "rag.db"
    max_upload_size_mb: int = 50

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )
