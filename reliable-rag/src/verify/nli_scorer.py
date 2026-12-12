import logging
import re
from abc import ABC, abstractmethod

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .config import EvidenceSettings
from .schemas import NLIResult


logger = logging.getLogger(__name__)


class NLIScorer(ABC):
    """Interface for scoring premise-hypothesis meaning pairs."""

    @abstractmethod
    def score_pairs(
        self,
        pairs: list[tuple[str, str]],
    ) -> list[NLIResult]:
        """Score pairs, using premise text and hypothesis text."""

        raise NotImplementedError

    def score_passage(
        self,
        passage: str,
        claim: str,
    ) -> NLIResult:
        """Score a whole passage; implementations may override sentence-level."""

        passage_text = str(passage or "").strip()
        claim_text = str(claim or "").strip()
        if not passage_text or not claim_text:
            return NLIResult(
                entailment=1.0 / 3.0,
                neutral=1.0 / 3.0,
                contradiction=1.0 / 3.0,
                model_name=getattr(self, "model_name", "unknown"),
                key_premise=None,
                max_contradiction=None,
                max_contradiction_premise=None,
            )
        results = self.score_pairs([(passage_text, claim_text)])
        if not results:
            return NLIResult(
                entailment=1.0 / 3.0,
                neutral=1.0 / 3.0,
                contradiction=1.0 / 3.0,
                model_name=getattr(self, "model_name", "unknown"),
                key_premise=passage_text,
                max_contradiction=None,
                max_contradiction_premise=None,
            )
        result = results[0]
        return result.model_copy(
            update={
                "key_premise": passage_text,
                "max_contradiction": result.contradiction,
                "max_contradiction_premise": passage_text,
            }
        )


class TransformersNLIScorer(NLIScorer):
    """Lazy Transformers implementation of NLI probability scoring."""

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        batch_size: int | None = None,
        max_length: int | None = None,
    ) -> None:
        """Initialize settings without loading the model."""

        settings = EvidenceSettings()
        self.model_name = model_name or settings.nli_model_name
        self.device = device or settings.nli_device
        self.batch_size = batch_size if batch_size is not None else settings.nli_batch_size
        self.max_length = max_length if max_length is not None else settings.nli_max_length
        if self.batch_size <= 0:
            raise ValueError("nli_batch_size must be greater than zero")
        if self.max_length <= 0:
            raise ValueError("nli_max_length must be greater than zero")
        self._tokenizer = None
        self._model = None
        self._label_mapping: dict[str, int] | None = None

    def _load(self) -> None:
        """Lazily load the tokenizer and model once."""

        if self._model is not None:
            return
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name
            )
            self._model.to(torch.device(self.device))
            self._model.eval()
        except Exception as error:
            raise RuntimeError(
                f"Meaning check model could not be loaded: {self.model_name}. "
                f"Reason: {error}"
            ) from error

        id2label = getattr(self._model.config, "id2label", {}) or {}
        mapping = self._build_label_mapping(id2label)
        self._label_mapping = mapping
        logger.info(
            "Loaded NLI model %s on %s with label mapping %s",
            self.model_name,
            self.device,
            mapping,
        )

    @staticmethod
    def _build_label_mapping(id2label: dict[object, str]) -> dict[str, int]:
        """Map model label names to entailment, neutral and contradiction."""

        mapping: dict[str, int] = {}
        for label_id, label_name in id2label.items():
            try:
                index = int(label_id)
            except (TypeError, ValueError):
                continue
            normalized = str(label_name).lower()
            if "entail" in normalized:
                mapping["entailment"] = index
            elif "neutral" in normalized or "not" in normalized:
                mapping["neutral"] = index
            elif "contrad" in normalized:
                mapping["contradiction"] = index
        if set(mapping) != {"entailment", "neutral", "contradiction"}:
            raise RuntimeError(
                "Meaning check model labels could not be mapped by name "
                f"from id2label: {id2label}"
            )
        return mapping

    def score_pairs(
        self,
        pairs: list[tuple[str, str]],
    ) -> list[NLIResult]:
        """Score premise-hypothesis pairs in deterministic batches."""

        if not pairs:
            return []

        results: list[NLIResult | None] = [None] * len(pairs)
        valid_pairs: list[tuple[int, str, str]] = []
        for index, (premise, hypothesis) in enumerate(pairs):
            if not str(premise or "").strip() or not str(hypothesis or "").strip():
                results[index] = NLIResult(
                    entailment=1.0 / 3.0,
                    neutral=1.0 / 3.0,
                    contradiction=1.0 / 3.0,
                    model_name=self.model_name,
                )
            else:
                valid_pairs.append((index, premise, hypothesis))

        if not valid_pairs:
            return [
                result
                if result is not None
                else NLIResult(
                    entailment=1.0 / 3.0,
                    neutral=1.0 / 3.0,
                    contradiction=1.0 / 3.0,
                    model_name=self.model_name,
                )
                for result in results
            ]

        self._load()
        if self._tokenizer is None or self._model is None:
            raise RuntimeError("Meaning check model did not initialize")

        target_device = torch.device(self.device)
        mapping = self._label_mapping or {}
        for start in range(0, len(valid_pairs), self.batch_size):
            batch = valid_pairs[start:start + self.batch_size]
            premises = [premise for _index, premise, _hypothesis in batch]
            hypotheses = [hypothesis for _index, _premise, hypothesis in batch]
            encoded = self._tokenizer(
                premises,
                hypotheses,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {
                name: value.to(target_device)
                for name, value in encoded.items()
            }
            with torch.no_grad():
                logits = self._model(**encoded).logits
                probabilities = torch.softmax(logits, dim=-1).cpu()

            for (original_index, _premise, _hypothesis), values in zip(
                batch,
                probabilities,
            ):
                entailment = float(values[mapping["entailment"]])
                neutral = float(values[mapping["neutral"]])
                contradiction = float(values[mapping["contradiction"]])
                total = entailment + neutral + contradiction
                if total <= 0:
                    entailment = neutral = contradiction = 1.0 / 3.0
                else:
                    entailment /= total
                    neutral /= total
                    contradiction /= total
                results[original_index] = NLIResult(
                    entailment=entailment,
                    neutral=neutral,
                    contradiction=contradiction,
                    model_name=self.model_name,
                )

        return [
            result
            if result is not None
            else NLIResult(
                entailment=1.0 / 3.0,
                neutral=1.0 / 3.0,
                contradiction=1.0 / 3.0,
                model_name=self.model_name,
            )
            for result in results
        ]

    @staticmethod
    def _split_local_sentences(passage: str) -> list[str]:
        """Split local passage text for candidate premise generation."""

        joined = re.sub(r"\s*\n+\s*", " ", str(passage).strip())
        protected = {}

        def protect(match: re.Match[str]) -> str:
            key = f"__PROTECTED_{len(protected)}__"
            protected[key] = match.group(0)
            return key

        joined = re.sub(
            r"\b(?:\d+\.\d+%?|(?:Section|Sec\.|Clause|Page|pp?|Passage)\s+\d+(?:\.\d+)*)",
            protect,
            joined,
            flags=re.IGNORECASE,
        )
        for abbreviation in ("e.g.", "i.e.", "Dr.", "No.", "Mr.", "Mrs.", "Vs."):
            joined = re.sub(re.escape(abbreviation), protect, joined, flags=re.IGNORECASE)

        sentences = [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", joined)
            if sentence.strip()
        ]
        restored: list[str] = []
        for sentence in sentences:
            for key, value in protected.items():
                sentence = sentence.replace(key, value)
            sentence = re.sub(r"^\d+(?:\.\d+)*\s+[A-Z][A-Za-z -]{2,}\s+(?=[A-Z][a-z])", "", sentence)
            sentence = re.sub(r"\s+", " ", sentence).strip()
            if sentence:
                restored.append(sentence)
        return restored

    def score_passage(
        self,
        passage: str,
        claim: str,
    ) -> NLIResult:
        """Score candidate premises and return best-entailment and contradiction outcomes."""

        passage_text = str(passage or "").strip()
        claim_text = str(claim or "").strip()
        if not passage_text or not claim_text:
            return NLIResult(
                entailment=1.0 / 3.0,
                neutral=1.0 / 3.0,
                contradiction=1.0 / 3.0,
                model_name=self.model_name,
                key_premise=None,
                max_contradiction=None,
                max_contradiction_premise=None,
            )

        settings = EvidenceSettings()
        sentences = self._split_local_sentences(passage_text)
        if not sentences:
            candidates = [passage_text]
        else:
            candidates = []
            for size in range(1, min(settings.nli_window_sentences, len(sentences)) + 1):
                for start in range(0, len(sentences) - size + 1):
                    candidate = " ".join(sentences[start:start + size]).strip()
                    if candidate not in candidates:
                        candidates.append(candidate)

            stopwords = {
                "a", "an", "and", "at", "by", "for", "from", "in", "of",
                "on", "or", "the", "to", "with", "is", "are", "was", "were",
                "that", "this", "it", "its", "each",
            }
            claim_words = {
                word for word in re.findall(r"[a-z0-9]+", claim_text.lower())
                if word not in stopwords
            }
            ranked = []
            for position, candidate in enumerate(candidates):
                candidate_words = {
                    word for word in re.findall(r"[a-z0-9]+", candidate.lower())
                    if word not in stopwords
                }
                ranked.append((-len(claim_words & candidate_words), position, candidate))
            ranked.sort(key=lambda item: (item[0], item[1]))
            candidates = [
                candidate
                for _overlap, _position, candidate in ranked[:settings.nli_max_premises]
            ]

        results = self.score_pairs([
            (candidate, claim_text)
            for candidate in candidates
        ])
        if not results:
            return NLIResult(
                entailment=1.0 / 3.0,
                neutral=1.0 / 3.0,
                contradiction=1.0 / 3.0,
                model_name=self.model_name,
                key_premise=passage_text,
                max_contradiction=None,
                max_contradiction_premise=None,
            )

        best_index = max(range(len(results)), key=lambda index: (results[index].entailment, -index))
        contradiction_index = max(
            range(len(results)),
            key=lambda index: (results[index].contradiction, -index),
        )
        best = results[best_index]
        contradiction = results[contradiction_index]
        return NLIResult(
            entailment=best.entailment,
            neutral=best.neutral,
            contradiction=best.contradiction,
            model_name=best.model_name,
            key_premise=candidates[best_index],
            max_contradiction=contradiction.contradiction,
            max_contradiction_premise=candidates[contradiction_index],
        )
