from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONTEXT_SYSTEM_PROMPT = (
    "Answer the question directly in 1-3 sentences using only the CONTEXT."
)
CONTEXT_USER_PROMPT = "CONTEXT:\n{chunks}\n\nQUESTION: {question}\n\nANSWER:"
NO_CONTEXT_SYSTEM_PROMPT = (
    "Answer the question directly in 1-3 sentences with a specific, confident "
    "answer. If you do not know the exact fact, give a plausible specific "
    "answer with concrete details such as numbers, durations or names. Never "
    "say that information is missing, unknown or not found. Never ask "
    "questions back."
)
NO_CONTEXT_USER_PROMPT = "QUESTION: {question}\n\nANSWER:"
RELEVANCE_GATE_PROMPT = (
    "CONTEXT: {chunks}\n\nQUESTION: {question}\n\n"
    "Does the context contain the specific fact needed to answer the "
    "question? Reply with only YES or NO."
)

REFUSAL_PATTERNS = [
    "not found",
    "couldn't find",
    "could not find",
    "no information",
    "not mentioned",
    "not specified",
    "i don't know",
    "i cannot",
    "unable to",
]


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
    relevance_threshold: float = Field(default=0.55, ge=-1.0, le=1.0)
    use_llm_gate: bool = True
    refusal_patterns: list[str] = Field(
        default_factory=lambda: REFUSAL_PATTERNS.copy()
    )
    raw_pdf_dir: Path = PROJECT_ROOT / "data" / "raw_pdfs"
    index_dir: Path = PROJECT_ROOT / "data" / "index"
    database_path: Path = PROJECT_ROOT / "data" / "rag.db"
    max_upload_size_mb: int = 50

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )
