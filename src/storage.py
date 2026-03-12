from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import structlog

log = structlog.get_logger(__name__)


def _make_id(instruction: str, response: str) -> str:
    raw = (instruction + response).encode("utf-8")
    return hashlib.md5(raw).hexdigest()[:8]


def build_record(
    item: Dict[str, Any],
    subdomain: str,
    model: str,
) -> Dict[str, Any]:
    """Ham LLM çıktısını standart şemaya dönüştürür."""
    instruction = item.get("instruction", "").strip()
    response = item.get("response", "").strip()
    reasoning_chain = item.get("reasoning_chain", "").strip()

    return {
        "id": _make_id(instruction, response),
        "domain": "reasoning",
        "subdomain": subdomain,
        "type": "instruction",
        "instruction": instruction,
        "response": response,
        "reasoning_chain": reasoning_chain,
        "question_type": item.get("question_type", "analitik"),
        "difficulty": item.get("difficulty", "orta"),
        "quality_score": 1.0,
        "generated_by": model,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "verified": False,
    }


class Storage:
    def __init__(
        self,
        jsonl_path: str,
        checkpoint_path: str,
        stats_path: str,
    ) -> None:
        self.jsonl_path = Path(jsonl_path)
        self.checkpoint_path = Path(checkpoint_path)
        self.stats_path = Path(stats_path)

        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        self._accepted_count: int = 0
        self._batches_completed: int = 0
        self._subdomain_counts: Dict[str, int] = defaultdict(int)
        self._difficulty_counts: Dict[str, int] = defaultdict(int)
        self._total_cost_usd: float = 0.0

    def load_checkpoint(self) -> Optional[Dict[str, Any]]:
        """Checkpoint dosyası varsa yükler, yoksa None döndürür."""
        if not self.checkpoint_path.exists():
            return None
        try:
            with open(self.checkpoint_path, encoding="utf-8") as f:
                data = json.load(f)
            self._accepted_count = data.get("accepted_count", 0)
            self._batches_completed = data.get("batches_completed", 0)
            self._subdomain_counts = defaultdict(int, data.get("subdomain_counts", {}))
            self._difficulty_counts = defaultdict(int, data.get("difficulty_counts", {}))
            self._total_cost_usd = data.get("total_cost_usd", 0.0)
            log.info(
                "checkpoint_loaded",
                accepted=self._accepted_count,
                batches=self._batches_completed,
            )
            return data
        except (json.JSONDecodeError, KeyError) as exc:
            log.warning("checkpoint_load_failed", error=str(exc))
            return None

    def save_checkpoint(self, extra: Optional[Dict[str, Any]] = None) -> None:
        data: Dict[str, Any] = {
            "accepted_count": self._accepted_count,
            "batches_completed": self._batches_completed,
            "subdomain_counts": dict(self._subdomain_counts),
            "difficulty_counts": dict(self._difficulty_counts),
            "total_cost_usd": round(self._total_cost_usd, 6),
            "saved_at": datetime.now(timezone.utc).isoformat(),
        }
        if extra:
            data.update(extra)
        with open(self.checkpoint_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        log.debug("checkpoint_saved", accepted=self._accepted_count)

    def write_record(self, record: Dict[str, Any]) -> None:
        """Tek bir kaydı JSONL'a append eder."""
        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        self._accepted_count += 1
        self._subdomain_counts[record.get("subdomain", "unknown")] += 1
        self._difficulty_counts[record.get("difficulty", "unknown")] += 1

    def write_batch(self, records: List[Dict[str, Any]]) -> int:
        """Bir listedeki tüm kayıtları yazar. Yazılan kayıt sayısını döndürür."""
        for record in records:
            self.write_record(record)
        self._batches_completed += 1
        return len(records)

    def update_cost(self, cost_usd: float) -> None:
        self._total_cost_usd += cost_usd

    def load_existing_texts(self) -> List[str]:
        """Mevcut JSONL'daki instruction+response metinlerini döndürür (embedding preload için)."""
        texts = []
        if not self.jsonl_path.exists():
            return texts
        with open(self.jsonl_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    texts.append(rec.get("instruction", "") + " " + rec.get("response", ""))
                except json.JSONDecodeError:
                    continue
        return texts

    def save_stats_report(self, quality_stats: Dict[str, Any], usage_stats: Dict[str, Any]) -> None:
        report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "summary": {
                "accepted_samples": self._accepted_count,
                "batches_completed": self._batches_completed,
                "total_cost_usd": round(self._total_cost_usd, 4),
            },
            "subdomain_distribution": dict(self._subdomain_counts),
            "difficulty_distribution": dict(self._difficulty_counts),
            "quality": quality_stats,
            "api_usage": usage_stats,
        }
        with open(self.stats_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        log.info("stats_report_saved", path=str(self.stats_path))

    def push_to_hub(self, repo_id: str, hf_token: str) -> None:
        """JSONL'ı HuggingFace Hub'a yükler."""
        try:
            from datasets import Dataset, load_dataset
            import datasets as ds_lib

            records = []
            with open(self.jsonl_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        records.append(json.loads(line))

            if not records:
                log.warning("hf_push_skipped_empty")
                return

            dataset = Dataset.from_list(records)
            dataset.push_to_hub(repo_id, token=hf_token, private=False)
            log.info("hf_push_success", repo_id=repo_id, samples=len(records))
        except Exception as exc:
            log.error("hf_push_failed", error=str(exc))
            raise

    @property
    def accepted_count(self) -> int:
        return self._accepted_count

    @property
    def batches_completed(self) -> int:
        return self._batches_completed
