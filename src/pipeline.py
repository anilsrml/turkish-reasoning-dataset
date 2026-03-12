from __future__ import annotations

import asyncio
import random
import time
from typing import Any, Dict, List, Optional

import structlog

from src.config import AppConfig, EnvSettings
from src.llm_client import CostCapExceededError, LLMClient
from src.prompt_engine import build_batch_prompt, sample_subdomain_and_difficulty
from src.quality_pipeline import QualityPipeline
from src.storage import Storage, build_record

log = structlog.get_logger(__name__)


class Pipeline:
    def __init__(
        self,
        config: AppConfig,
        env: EnvSettings,
        resume: bool = False,
        push_to_hub: bool = False,
        target_override: Optional[int] = None,
    ) -> None:
        self.config = config
        self.env = env
        self.resume = resume
        self.push_to_hub = push_to_hub
        self.target = target_override or config.pipeline.target_samples

        self.storage = Storage(
            jsonl_path=config.output.jsonl_path,
            checkpoint_path=config.output.checkpoint_path,
            stats_path=config.output.stats_path,
        )
        self.quality = QualityPipeline(config.quality)
        self._rng = random.Random()
        self._batch_counter = 0

    def _setup_logging(self) -> None:
        import logging
        import os
        from pathlib import Path

        import structlog

        log_path = Path(self.config.output.log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        structlog.configure(
            processors=[
                structlog.stdlib.add_log_level,
                structlog.stdlib.add_logger_name,
                structlog.processors.TimeStamper(fmt="iso"),
                structlog.processors.JSONRenderer(),
            ],
            wrapper_class=structlog.stdlib.BoundLogger,
            context_class=dict,
            logger_factory=structlog.stdlib.LoggerFactory(),
        )

    def _restore_from_checkpoint(self) -> None:
        checkpoint = self.storage.load_checkpoint()
        if checkpoint is None:
            return

        existing_texts = self.storage.load_existing_texts()
        if existing_texts:
            self.quality.preload_existing_embeddings(existing_texts)

        log.info(
            "resumed_from_checkpoint",
            accepted=self.storage.accepted_count,
            batches=self.storage.batches_completed,
        )

    async def _process_batch(
        self,
        client: LLMClient,
        subdomain_name: str,
        seed_offset: int,
    ) -> List[Dict[str, Any]]:
        """Tek bir batch'i üretir, filtreler ve kayıt listesi döndürür."""
        sd, diff = sample_subdomain_and_difficulty(self.config, self._rng)
        system_prompt, user_prompt = build_batch_prompt(
            sd, diff, self.config.pipeline.batch_size, seed_offset
        )

        try:
            llm_response = await client.generate_batch(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                subdomain=sd.name,
                difficulty=diff.name,
            )
        except CostCapExceededError:
            raise
        except Exception as exc:
            log.warning("batch_generation_error", error=str(exc))
            return []

        self.storage.update_cost(llm_response.cost_usd)

        records = []
        for item in llm_response.parsed_items:
            item["difficulty"] = item.get("difficulty", diff.name)
            passed, reason = self.quality.filter(item)
            if passed:
                record = build_record(
                    item=item,
                    subdomain=sd.name,
                    model=llm_response.model,
                )
                records.append(record)

        return records

    async def run(self) -> None:
        self._setup_logging()
        log.info("pipeline_start", target=self.target, resume=self.resume)
        start_time = time.monotonic()

        if self.resume:
            self._restore_from_checkpoint()

        semaphore = asyncio.Semaphore(self.config.pipeline.max_concurrent_requests)

        async def bounded_batch(client: LLMClient, seed: int) -> List[Dict[str, Any]]:
            async with semaphore:
                return await self._process_batch(client, subdomain_name="weighted", seed_offset=seed)

        async with LLMClient(self.config, self.env) as client:
            seed = self._batch_counter
            try:
                while self.storage.accepted_count < self.target:
                    remaining = self.target - self.storage.accepted_count
                    needed_batches = min(
                        self.config.pipeline.max_concurrent_requests,
                        max(1, (remaining // self.config.pipeline.batch_size) + 1),
                    )

                    tasks = [
                        asyncio.create_task(bounded_batch(client, seed + i))
                        for i in range(needed_batches)
                    ]
                    seed += needed_batches

                    results = await asyncio.gather(*tasks, return_exceptions=True)

                    for result in results:
                        if isinstance(result, CostCapExceededError):
                            log.error("cost_cap_reached_stopping")
                            raise result
                        if isinstance(result, Exception):
                            log.warning("batch_task_error", error=str(result))
                            continue
                        if result:
                            written = self.storage.write_batch(result)
                            log.info(
                                "batch_written",
                                written=written,
                                total_accepted=self.storage.accepted_count,
                                remaining=self.target - self.storage.accepted_count,
                            )

                        if self.storage.accepted_count >= self.target:
                            break

                    if self.storage.batches_completed % (self.config.pipeline.checkpoint_interval // self.config.pipeline.batch_size) == 0:
                        self.storage.save_checkpoint(
                            extra={"usage": client.get_usage_summary()}
                        )

                    if self.storage.accepted_count >= self.target:
                        break

            except CostCapExceededError:
                log.warning("pipeline_stopped_cost_cap", accepted=self.storage.accepted_count)

            usage = client.get_usage_summary()

        elapsed = time.monotonic() - start_time

        self.storage.save_checkpoint(extra={"usage": usage, "completed": True})
        self.storage.save_stats_report(
            quality_stats=self.quality.get_stats(),
            usage_stats=usage,
        )

        log.info(
            "pipeline_complete",
            accepted=self.storage.accepted_count,
            elapsed_seconds=round(elapsed, 1),
            total_cost_usd=usage.get("total_cost_usd", 0),
        )

        if self.push_to_hub and self.env.hf_token:
            log.info("pushing_to_hub", repo_id=self.env.hf_repo_id)
            self.storage.push_to_hub(self.env.hf_repo_id, self.env.hf_token)
        elif self.push_to_hub and not self.env.hf_token:
            log.warning("hf_push_skipped_no_token")

        self._print_summary(elapsed, usage)

    def _print_summary(self, elapsed: float, usage: Dict[str, Any]) -> None:
        qs = self.quality.get_stats()
        print("\n" + "=" * 60)
        print("  PIPELINE TAMAMLANDI")
        print("=" * 60)
        print(f"  Kabul edilen örnek : {self.storage.accepted_count}")
        print(f"  Hedef              : {self.target}")
        print(f"  Kontrol edilen     : {qs['total_checked']}")
        print(f"  Kalite geçiş oranı : {qs['pass_rate']:.1%}")
        print(f"  Toplam maliyet     : ${usage.get('total_cost_usd', 0):.4f}")
        print(f"  Toplam süre        : {elapsed:.0f} saniye")
        print(f"  Çıktı dosyası      : {self.config.output.jsonl_path}")
        print("=" * 60 + "\n")
