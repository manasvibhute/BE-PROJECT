from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class EvidenceSettings(BaseSettings):
    """Settings for claim-level evidence retrieval."""

    evidence_top_k: int = 3
    evidence_candidate_k: int = 10
    evidence_dedup_overlap: float = 0.6
    nli_model_name: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
    nli_device: str = "cpu"
    nli_batch_size: int = 8
    nli_max_length: int = 512
    nli_max_premises: int = 4
    nli_window_sentences: int = 2
    claim_dedup_overlap: float = 0.9
    label_support_threshold: float = 0.80
    label_contradiction_threshold: float = 0.70
    label_low_support_threshold: float = 0.20
    w_entailment: float = 0.60
    w_similarity: float = 0.20
    w_retrieval: float = 0.20
    w_contradiction: float = 0.50
    label_conflict_policy: str = "flag_uncertain"
    label_conflict_threshold: float = 0.50
    decomposer_collapse_conditionals: bool = True

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )
