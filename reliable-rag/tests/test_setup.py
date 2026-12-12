import sys
from pathlib import Path

from fastapi.testclient import TestClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from api.main import app
from rag.config import Settings


def test_config_and_health_endpoint() -> None:
    settings = Settings(_env_file=None)

    assert settings.embedding_model_name == "BAAI/bge-small-en-v1.5"
    assert settings.chunk_size == 500
    assert settings.chunk_overlap == 100
    assert settings.top_k == 4
    assert settings.ollama_base_url == "http://localhost:11434"
    assert settings.llm_model_name == "qwen3:4b"

    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
