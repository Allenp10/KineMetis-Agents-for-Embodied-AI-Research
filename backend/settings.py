import json
import os
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, model_validator

from .messages import Strict
from .security import host_enabled
from .store import clean

ROOT = Path(__file__).resolve().parents[1]


class Agent(Strict):
    provider: Literal["mock", "openai", "deepseek", "compatible", "ollama", "vllm"] = (
        "mock"
    )
    model: str = "offline"
    role: str
    prompt: str
    url: str = ""
    temperature: float | None = Field(None, ge=0, le=2)
    effort: str | None = None
    output: int = Field(4096, ge=128, le=64000)
    context: int = Field(32000, ge=2048, le=200000)
    # Optional, operator-tested upper bound for native Ollama retries.
    max_context: int | None = Field(None, ge=2048, le=200000)
    timeout: int = Field(120, ge=1, le=3600)
    retries: int = Field(2, ge=0, le=5)
    rpm: int = Field(30, ge=1, le=1000)
    json_mode: bool = True
    stream_usage: bool = True

    @model_validator(mode="after")
    def check(self):
        if self.output >= self.context:
            raise ValueError("output")
        if self.max_context is not None and self.max_context < self.context:
            raise ValueError("max_context")
        if self.provider != "mock" and self.model in ("", "offline"):
            raise ValueError("model")
        if self.provider == "compatible" and not self.url:
            raise ValueError("Endpoint required")
        if self.url:
            u = urlsplit(self.url)
            if (
                any(ord(c) <= 32 or c == "\\" for c in self.url)
                or u.scheme not in ("http", "https")
                or not u.hostname
                or u.username
                or u.password
                or u.query
                or u.fragment
            ):
                raise ValueError("url")
            if u.hostname not in ("127.0.0.1", "localhost") and u.scheme != "https":
                raise ValueError("https")
        if self.provider in ("openai", "deepseek") and self.url:
            raise ValueError("use compatible")
        return self

    @property
    def capabilities(self):
        return dict(
            responses=self.provider == "openai",
            temperature=self.provider not in ("mock", "openai", "deepseek"),
            effort=self.provider in ("openai", "deepseek", "compatible"),
            usage=self.stream_usage,
            json=self.json_mode,
        )


class Limits(Strict):
    tokens: int | None = Field(None, ge=0, strict=True)
    dollars: float | None = Field(None, ge=0, strict=True)


class SpendingLimits(Strict):
    daily: Limits = Field(default_factory=Limits)
    worker: Limits = Field(default_factory=Limits)
    supervisor: Limits = Field(default_factory=Limits)


class Settings(Strict):
    budget_revision: int = Field(0, ge=0)
    limits: SpendingLimits = Field(default_factory=SpendingLimits)
    worker: Agent
    supervisor: Agent
    concurrency: int = Field(2, ge=1, le=8)
    max_reviews: int = Field(3, ge=0, le=10)
    max_steps: int = Field(40, ge=1, le=200)
    project_tokens: int = Field(1000000, gt=0)
    project_dollars: float = Field(20, ge=0)
    pricing_version: str = "2026-12-standard-peak"
    prices: dict[str, tuple[float, float, float]] = {
        "gpt-6.3-astra": (8, 0.4, 40),
        "deepseek-v4-pro": (1.32, 0.044, 3.96),
        "deepseek-flash": (0.30, 0.006, 1.2),
    }
    disabled: list[str] = []
    require_approval: list[str] = []
    execution: Literal["disabled", "host", "docker"] = "disabled"
    timeout: int = Field(120, ge=2, le=86400)
    memory_mb: int = Field(1024, ge=64, le=65536)
    notifications: bool = True
    logging: Literal["INFO", "WARNING", "ERROR"] = "INFO"

    @model_validator(mode="after")
    def validate_price(self):
        if any(min(r) < 0 for r in self.prices.values()):
            raise ValueError("rates")
        for a in (self.worker, self.supervisor):
            if a.provider in ("openai", "deepseek", "compatible") and (
                a.model not in self.prices or not max(self.prices[a.model])
            ):
                raise ValueError("price")
        return self


def settings(s):
    existing = s.all("settings")
    if existing:
        cfg = Settings.model_validate(existing[0]["value"]).model_dump(mode="json")
        if cfg["execution"] == "host" and not host_enabled():
            cfg["execution"] = "disabled"
        return cfg
    data = json.loads((ROOT / "configs/default.json").read_text())
    for role in ("worker", "supervisor"):
        data[role]["prompt"] = (ROOT / "prompts" / f"{role}.txt").read_text(
            encoding="utf8"
        )
        for k in ("model", "provider", "url"):
            v = os.getenv(f"{role}_{k}".upper())
            if v:
                data[role][k] = v
    return clean(Settings.model_validate(data).model_dump(mode="json"))
