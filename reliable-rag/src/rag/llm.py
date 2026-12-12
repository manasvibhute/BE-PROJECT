import logging
import re
import time
from abc import ABC, abstractmethod

import requests

from .config import Settings


logger = logging.getLogger(__name__)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_OPEN_THINK_BLOCK_RE = re.compile(r"<think>.*", flags=re.DOTALL | re.IGNORECASE)


def strip_thinking(text: str) -> str:
    """Remove Qwen thinking blocks from model output."""

    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _OPEN_THINK_BLOCK_RE.sub("", cleaned)
    return cleaned.strip()


class LLMClient(ABC):
    """Abstract interface for text generation."""

    @abstractmethod
    def generate(self, prompt: str, system: str | None = None) -> str:
        """Generate a response for a prompt."""

        raise NotImplementedError


class OllamaClient(LLMClient):
    """LLM client for the local Ollama chat API."""

    def __init__(
        self,
        model_name: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        temperature: float | None = None,
        seed: int | None = None,
        num_ctx: int | None = None,
    ) -> None:
        """Initialize an Ollama client with deterministic generation settings."""

        settings = Settings()
        self.model_name = model_name or settings.llm_model_name
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.timeout = timeout if timeout is not None else settings.llm_timeout_seconds
        self.temperature = (
            temperature if temperature is not None else settings.llm_temperature
        )
        self.seed = seed if seed is not None else settings.llm_seed
        self.num_ctx = num_ctx if num_ctx is not None else settings.llm_num_ctx
        if self.timeout <= 0:
            raise ValueError("Ollama timeout must be greater than zero")
        if self.num_ctx <= 0:
            raise ValueError("Ollama num_ctx must be greater than zero")

    def generate(self, prompt: str, system: str | None = None) -> str:
        """Call Ollama and return clean generated text."""

        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "think": False,
            "options": {
                "temperature": self.temperature,
                "seed": self.seed,
                "num_ctx": self.num_ctx,
            },
        }

        started = time.perf_counter()
        try:
            response = requests.post(url, json=payload, timeout=self.timeout)
        except requests.Timeout as error:
            raise RuntimeError(
                f"Ollama request timed out after {self.timeout:.1f} seconds"
            ) from error
        except requests.ConnectionError as error:
            raise RuntimeError(
                f"Could not connect to Ollama at {self.base_url}. "
                "Make sure Ollama is running."
            ) from error
        except requests.RequestException as error:
            raise RuntimeError(f"Ollama request failed: {error}") from error

        latency = time.perf_counter() - started
        if response.status_code == 404:
            raise RuntimeError(
                f"Ollama model '{self.model_name}' was not found. "
                f"Pull it with: ollama pull {self.model_name}"
            )
        if response.status_code >= 400:
            detail = response.text.strip() or "unknown Ollama error"
            raise RuntimeError(
                f"Ollama returned HTTP {response.status_code}: {detail}"
            )

        try:
            content = response.json()["message"]["content"]
        except (requests.exceptions.JSONDecodeError, KeyError, TypeError) as error:
            raise RuntimeError("Ollama returned an invalid chat response") from error
        if not isinstance(content, str):
            raise RuntimeError("Ollama returned non-text content")

        cleaned = strip_thinking(content)
        logger.info(
            "Ollama model=%s latency=%.3fs output_chars=%d",
            self.model_name,
            latency,
            len(cleaned),
        )
        return cleaned