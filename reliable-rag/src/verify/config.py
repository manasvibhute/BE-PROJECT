from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class EvidenceSettings(BaseSettings):
    """Settings for claim-level evidence retrieval."""

    evidence_top_k: int = 3
    evidence_candidate_k: int = 10
    evidence_dedup_overlap: float = 0.6

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )
