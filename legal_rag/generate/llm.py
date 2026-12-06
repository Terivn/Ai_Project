"""Client gọi LLM tương thích OpenAI (OpenAI, DeepSeek, Ollama, vLLM, LM Studio)."""

from __future__ import annotations

import json
import logging
import os
import time

from .errors import safe_error_summary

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
                # Chỉ log tên lớp + mã HTTP, không log body phản hồi (#33 R-01).
                logger.warning("Gọi LLM thất bại (lần %d): %s", attempt + 1, safe_error_summary(exc))
                if attempt < self.max_retries:
                    time.sleep(1.5 * (attempt + 1))
        raise LLMError(f"Không gọi được LLM: {last_err}")


def effective_api_key(settings) -> str:
    """API key thực tế mà client sẽ dùng (settings hoặc ``OPENAI_API_KEY``).

    ``/health`` và ``build_llm`` phải cùng một nguồn để không báo
    ``unconfigured`` khi transport thật vẫn có key từ biến môi trường.
    """
    return settings.llm_api_key or os.getenv("OPENAI_API_KEY", "")


def effective_base_url(settings) -> str:
    """Base URL thực tế sau khi áp dụng mặc định riêng của Ollama."""
    provider = (settings.llm_provider or "extractive").lower()
    base_url = settings.llm_base_url
    if provider == "ollama" and base_url == "https://api.openai.com/v1":
        base_url = "http://localhost:11434/v1"
    return base_url


def build_llm(settings):
    """Trả về client hoặc ``None`` nếu dùng chế độ extractive offline."""
    provider = (settings.llm_provider or "extractive").lower()
    if provider in {"extractive", "offline", "none"}:
        return None
    return OpenAICompatibleClient(
        base_url=effective_base_url(settings),
        model=settings.llm_model,
        api_key=effective_api_key(settings),
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        timeout=settings.llm_timeout,
    )
