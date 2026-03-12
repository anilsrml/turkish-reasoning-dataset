from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import httpx
import structlog
from tenacity import (
    AsyncRetrying,
    RetryError,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.config import AppConfig, CostConfig, EnvSettings

log = structlog.get_logger(__name__)


@dataclass
class UsageStats:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_cost_usd: float = 0.0
    total_requests: int = 0
    failed_requests: int = 0

    def add(self, prompt_tokens: int, completion_tokens: int, cost: CostConfig) -> float:
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.total_requests += 1
        batch_cost = (
            prompt_tokens / 1_000_000 * cost.input_price_per_million
            + completion_tokens / 1_000_000 * cost.output_price_per_million
        )
        self.total_cost_usd += batch_cost
        return batch_cost


@dataclass
class LLMResponse:
    raw_text: str
    parsed_items: List[Dict[str, Any]]
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    model: str
    duration_ms: float


class CostCapExceededError(Exception):
    pass


class LLMClient:
    def __init__(self, config: AppConfig, env: EnvSettings) -> None:
        self.config = config
        self.env = env
        self.usage = UsageStats()
        self._client: Optional[httpx.AsyncClient] = None

    async def __aenter__(self) -> "LLMClient":
        self._client = httpx.AsyncClient(
            base_url=self.config.model.base_url,
            headers={
                "Authorization": f"Bearer {self.env.openrouter_api_key}",
                "HTTP-Referer": "https://github.com/turkish-reasoning-dataset",
                "X-Title": "Turkish Reasoning Dataset Pipeline",
                "Content-Type": "application/json",
            },
            timeout=120.0,
        )
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._client:
            await self._client.aclose()

    def _check_cost_cap(self) -> None:
        if self.usage.total_cost_usd >= self.config.cost.hard_cap_usd:
            raise CostCapExceededError(
                f"Maliyet limiti aşıldı: ${self.usage.total_cost_usd:.4f} >= ${self.config.cost.hard_cap_usd}"
            )

    def _extract_json_array(self, text: str) -> List[Dict[str, Any]]:
        """Model yanıtından JSON array'i çıkarır."""
        text = text.strip()

        # Markdown kod bloğu temizle
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.MULTILINE)
        text = re.sub(r"\s*```$", "", text, flags=re.MULTILINE)
        text = text.strip()

        # Direkt parse dene
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return parsed
        except json.JSONDecodeError:
            pass

        # İlk '[' ile son ']' arasını bul
        start = text.find("[")
        end = text.rfind("]")
        if start != -1 and end != -1 and end > start:
            try:
                parsed = json.loads(text[start : end + 1])
                if isinstance(parsed, list):
                    return parsed
            except json.JSONDecodeError:
                pass

        log.warning("json_parse_failed", raw_text_preview=text[:200])
        return []

    async def generate_batch(
        self,
        system_prompt: str,
        user_prompt: str,
        subdomain: str,
        difficulty: str,
    ) -> LLMResponse:
        """Tek bir API çağrısıyla batch örnek üretir, retry ve maliyet kontrolü yapar."""
        self._check_cost_cap()

        if self._client is None:
            raise RuntimeError("LLMClient context manager içinde kullanılmalıdır.")

        start_time = time.monotonic()

        payload = {
            "model": self.config.model.primary,
            "temperature": self.config.model.temperature,
            "max_tokens": self.config.model.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }

        try:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(3),
                wait=wait_exponential(multiplier=1, min=2, max=30),
                retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
                reraise=True,
            ):
                with attempt:
                    response = await self._client.post("/chat/completions", json=payload)
                    response.raise_for_status()

        except RetryError as exc:
            self.usage.failed_requests += 1
            log.error(
                "api_call_failed_after_retries",
                subdomain=subdomain,
                difficulty=difficulty,
                error=str(exc),
            )
            raise
        except httpx.HTTPStatusError as exc:
            self.usage.failed_requests += 1
            log.error(
                "api_http_error",
                status_code=exc.response.status_code,
                body=exc.response.text[:300],
            )
            raise

        duration_ms = (time.monotonic() - start_time) * 1000
        data = response.json()

        raw_text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)

        batch_cost = self.usage.add(prompt_tokens, completion_tokens, self.config.cost)
        parsed_items = self._extract_json_array(raw_text)

        log.info(
            "batch_generated",
            subdomain=subdomain,
            difficulty=difficulty,
            items_parsed=len(parsed_items),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=round(batch_cost, 6),
            total_cost_usd=round(self.usage.total_cost_usd, 4),
            duration_ms=round(duration_ms, 1),
        )

        return LLMResponse(
            raw_text=raw_text,
            parsed_items=parsed_items,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=batch_cost,
            model=data.get("model", self.config.model.primary),
            duration_ms=duration_ms,
        )

    def get_usage_summary(self) -> Dict[str, Any]:
        return {
            "total_requests": self.usage.total_requests,
            "failed_requests": self.usage.failed_requests,
            "prompt_tokens": self.usage.prompt_tokens,
            "completion_tokens": self.usage.completion_tokens,
            "total_tokens": self.usage.prompt_tokens + self.usage.completion_tokens,
            "total_cost_usd": round(self.usage.total_cost_usd, 4),
            "remaining_budget_usd": round(
                self.config.cost.hard_cap_usd - self.usage.total_cost_usd, 4
            ),
        }
