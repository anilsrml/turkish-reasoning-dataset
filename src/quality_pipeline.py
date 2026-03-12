from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import structlog
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import QualityConfig

log = structlog.get_logger(__name__)

REQUIRED_FIELDS = {"instruction", "reasoning_chain", "response"}

ENGLISH_WORDS = frozenset(
    [
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "shall", "can", "this", "that", "these",
        "those", "and", "or", "but", "if", "in", "on", "at", "to", "for",
        "of", "with", "by", "from", "as", "into", "through", "during",
        "before", "after", "above", "below", "it", "its", "we", "they",
        "them", "their", "what", "which", "who", "when", "where", "why",
        "how", "all", "each", "every", "both", "few", "more", "most",
        "other", "some", "such", "no", "not", "only", "same", "than",
        "too", "very", "just", "because", "while", "although", "since",
        "step", "answer", "question", "solution", "therefore", "thus",
        "hence", "so", "then", "also", "moreover", "however", "although",
        "example", "note", "result", "final", "first", "second", "third",
    ]
)


@dataclass
class FilterResult:
    passed: bool
    reason: str = ""


@dataclass
class QualityStats:
    total_checked: int = 0
    passed: int = 0
    failed_format: int = 0
    failed_length: int = 0
    failed_language: int = 0
    failed_dedup: int = 0

    @property
    def pass_rate(self) -> float:
        if self.total_checked == 0:
            return 0.0
        return self.passed / self.total_checked


class QualityPipeline:
    def __init__(self, config: QualityConfig) -> None:
        self.config = config
        self.stats = QualityStats()
        self._embeddings: List[np.ndarray] = []
        self._model: Optional[SentenceTransformer] = None

    def _load_model(self) -> SentenceTransformer:
        if self._model is None:
            log.info("loading_embedding_model", model=self.config.embedding_model)
            self._model = SentenceTransformer(self.config.embedding_model)
            log.info("embedding_model_loaded")
        return self._model

    def check_format(self, item: Dict[str, Any]) -> FilterResult:
        missing = REQUIRED_FIELDS - set(item.keys())
        if missing:
            return FilterResult(False, f"Eksik alanlar: {missing}")
        for f_name in REQUIRED_FIELDS:
            if not isinstance(item[f_name], str) or not item[f_name].strip():
                return FilterResult(False, f"Boş alan: {f_name}")
        return FilterResult(True)

    def check_length(self, item: Dict[str, Any]) -> FilterResult:
        instruction = item.get("instruction", "")
        response = item.get("response", "")

        if len(instruction) < self.config.min_instruction_chars:
            return FilterResult(
                False,
                f"instruction çok kısa: {len(instruction)} < {self.config.min_instruction_chars}",
            )

        if len(response) < self.config.min_response_chars:
            return FilterResult(
                False,
                f"response çok kısa: {len(response)} < {self.config.min_response_chars}",
            )

        word_count = len(response.split())
        if word_count < self.config.min_response_words:
            return FilterResult(
                False,
                f"response kelime sayısı yetersiz: {word_count} < {self.config.min_response_words}",
            )

        return FilterResult(True)

    def check_language(self, item: Dict[str, Any]) -> FilterResult:
        text = " ".join(
            [
                item.get("instruction", ""),
                item.get("response", ""),
                item.get("reasoning_chain", ""),
            ]
        )
        tokens = re.findall(r"[a-zA-ZçğıİöşüÇĞÖŞÜ]+", text.lower())
        if not tokens:
            return FilterResult(False, "Metin içinde kelime bulunamadı")

        ascii_only_tokens = [t for t in tokens if re.match(r"^[a-z]+$", t)]
        english_count = sum(1 for t in ascii_only_tokens if t in ENGLISH_WORDS)

        ratio = english_count / len(tokens)
        if ratio > self.config.max_english_word_ratio:
            return FilterResult(
                False,
                f"İngilizce kelime oranı yüksek: {ratio:.2%} > {self.config.max_english_word_ratio:.0%}",
            )

        return FilterResult(True)

    def check_dedup(self, item: Dict[str, Any]) -> FilterResult:
        if not self._embeddings:
            return FilterResult(True)

        model = self._load_model()
        text = item.get("instruction", "") + " " + item.get("response", "")
        new_emb = model.encode([text], normalize_embeddings=True)

        existing = np.vstack(self._embeddings)
        sims = cosine_similarity(new_emb, existing)[0]
        max_sim = float(np.max(sims))

        if max_sim >= self.config.dedup_cosine_threshold:
            return FilterResult(
                False,
                f"Anlamsal duplicate tespit edildi: cosine={max_sim:.4f} >= {self.config.dedup_cosine_threshold}",
            )

        return FilterResult(True)

    def _register_embedding(self, item: Dict[str, Any]) -> None:
        model = self._load_model()
        text = item.get("instruction", "") + " " + item.get("response", "")
        emb = model.encode([text], normalize_embeddings=True)
        self._embeddings.append(emb[0])

    def filter(self, item: Dict[str, Any]) -> Tuple[bool, str]:
        """Tüm kalite kontrollerini uygular. (geçti, sebep) döndürür."""
        self.stats.total_checked += 1

        result = self.check_format(item)
        if not result.passed:
            self.stats.failed_format += 1
            log.debug("quality_fail_format", reason=result.reason)
            return False, result.reason

        result = self.check_length(item)
        if not result.passed:
            self.stats.failed_length += 1
            log.debug("quality_fail_length", reason=result.reason)
            return False, result.reason

        result = self.check_language(item)
        if not result.passed:
            self.stats.failed_language += 1
            log.debug("quality_fail_language", reason=result.reason)
            return False, result.reason

        result = self.check_dedup(item)
        if not result.passed:
            self.stats.failed_dedup += 1
            log.debug("quality_fail_dedup", reason=result.reason)
            return False, result.reason

        self._register_embedding(item)
        self.stats.passed += 1
        return True, "ok"

    def filter_batch(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        passed = []
        for item in items:
            ok, reason = self.filter(item)
            if ok:
                passed.append(item)
        return passed

    def get_stats(self) -> Dict[str, Any]:
        return {
            "total_checked": self.stats.total_checked,
            "passed": self.stats.passed,
            "pass_rate": round(self.stats.pass_rate, 4),
            "failed_format": self.stats.failed_format,
            "failed_length": self.stats.failed_length,
            "failed_language": self.stats.failed_language,
            "failed_dedup": self.stats.failed_dedup,
        }

    def preload_existing_embeddings(self, texts: List[str]) -> None:
        """Checkpoint'ten yüklenen mevcut örnekler için embedding'leri önceden hesaplar."""
        if not texts:
            return
        log.info("preloading_embeddings", count=len(texts))
        model = self._load_model()
        embeddings = model.encode(texts, normalize_embeddings=True, batch_size=64, show_progress_bar=True)
        self._embeddings = list(embeddings)
        log.info("embeddings_preloaded", count=len(self._embeddings))
