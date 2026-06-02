from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENAI_BASE_URL = "https://api.openai.com/v1"


@dataclass(frozen=True)
class OpenRouterConfig:
    api_key: str
    base_url: str = OPENROUTER_BASE_URL
    provider: str = "openrouter"

    @classmethod
    def from_file(cls, path: Path) -> "OpenRouterConfig":
        payload = json.loads(path.read_text(encoding="utf-8"))
        api_key = payload.get("apikey") or payload.get("api_key") or payload.get("key")
        if not api_key:
            raise RuntimeError(f"missing api key in {path}")
        provider = str(payload.get("provider") or "").strip().lower()
        base_url = str(payload.get("base_url") or "").strip()
        if not provider:
            if "api.openai.com" in base_url:
                provider = "openai"
            else:
                provider = "openrouter"
        if not base_url:
            base_url = OPENAI_BASE_URL if provider == "openai" else OPENROUTER_BASE_URL
        return cls(api_key=str(api_key), base_url=base_url, provider=provider)

    def is_openrouter(self) -> bool:
        return self.provider == "openrouter" or self.base_url.rstrip("/") == OPENROUTER_BASE_URL

    def is_openai(self) -> bool:
        return self.provider == "openai" or self.base_url.rstrip("/") == OPENAI_BASE_URL


def resolve_openrouter_model(model: str) -> str:
    if "/" in model:
        return model
    return f"openai/{model}" if model.startswith("gpt-") or model.startswith("o") else model
