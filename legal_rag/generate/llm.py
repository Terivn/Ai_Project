"""Client gọi LLM tương thích OpenAI (OpenAI, DeepSeek, Ollama, vLLM, LM Studio)."""

from __future__ import annotations

import json
import logging
import os
import time

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


class OpenAICompatibleClient:
    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "",
        temperature: float = 0.1,
        max_tokens: int = 700,
        timeout: int = 90,
        max_retries: int = 2,
    ) -> None:
        import requests

        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self._requests = requests

    @property
    def name(self) -> str:
        return self.model

    def chat(self, system: str, user: str) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._requests.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=self.timeout,
                )
                if resp.status_code >= 400:
                    raise LLMError(
                        f"LLM trả về HTTP {resp.status_code}: {resp.text[:300]}"
                    )
                data = resp.json()
                return data["choices"][0]["message"]["content"].strip()
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                logger.warning("Gọi LLM thất bại (lần %d): %s", attempt + 1, exc)
                if attempt < self.max_retries:
                    time.sleep(1.5 * (attempt + 1))
        raise LLMError(f"Không gọi được LLM: {last_err}")


def build_llm(settings):
    """Trả về client hoặc ``None`` nếu dùng chế độ extractive offline."""
    provider = (settings.llm_provider or "extractive").lower()
    if provider in {"extractive", "offline", "none"}:
        return None
    base_url = settings.llm_base_url
    if provider == "ollama" and base_url == "https://api.openai.com/v1":
        base_url = "http://localhost:11434/v1"
    return OpenAICompatibleClient(
        base_url=base_url,
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        timeout=settings.llm_timeout,
    )
