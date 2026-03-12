from __future__ import annotations

import os
from pathlib import Path
from typing import List

import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class PipelineConfig(BaseModel):
    target_samples: int = 2000
    batch_size: int = 10
    max_concurrent_requests: int = 3
    checkpoint_interval: int = 100


class ModelConfig(BaseModel):
    primary: str = "deepseek/deepseek-v3.2" 
    temperature: float = 0.8
    max_tokens: int = 4096
    base_url: str = "https://openrouter.ai/api/v1"


class CostConfig(BaseModel):
    hard_cap_usd: float = 10.0
    input_price_per_million: float = 0.27
    output_price_per_million: float = 1.10


class SubdomainConfig(BaseModel):
    name: str
    label: str
    weight: float

    @field_validator("weight")
    @classmethod
    def weight_must_be_positive(cls, v: float) -> float:
        if not 0 < v <= 1:
            raise ValueError("weight must be between 0 and 1")
        return v


class DifficultyConfig(BaseModel):
    name: str
    label: str
    weight: float


class QualityConfig(BaseModel):
    min_instruction_chars: int = 20
    min_response_chars: int = 50
    min_response_words: int = 10
    max_english_word_ratio: float = 0.05
    dedup_cosine_threshold: float = 0.92
    embedding_model: str = "emrecan/bert-base-turkish-cased-mean-nli-stsb-tr"


class OutputConfig(BaseModel):
    jsonl_path: str = "data/output/reasoning_dataset.jsonl"
    checkpoint_path: str = "checkpoints/progress.json"
    stats_path: str = "data/output/stats_report.json"
    log_path: str = "logs/pipeline.log"


class AppConfig(BaseModel):
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    cost: CostConfig = Field(default_factory=CostConfig)
    subdomains: List[SubdomainConfig] = Field(default_factory=list)
    difficulty_levels: List[DifficultyConfig] = Field(default_factory=list)
    quality: QualityConfig = Field(default_factory=QualityConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)


class EnvSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    openrouter_api_key: str = ""
    hf_token: str = ""
    hf_repo_id: str = "turkish-reasoning-dataset"


def load_config(config_path: str | Path = "config/config.yaml") -> AppConfig:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config dosyası bulunamadı: {path}")
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return AppConfig.model_validate(raw)


def load_env() -> EnvSettings:
    return EnvSettings()
