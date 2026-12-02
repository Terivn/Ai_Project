"""Client gọi LLM tương thích OpenAI (OpenAI, DeepSeek, Ollama, vLLM, LM Studio).

Chính sách lỗi (#4, W1-C4) — demo không bao giờ phải chờ LLM quá lâu:

* ``400/401/403/404`` → **không thử lại**, ném :class:`LLMConfigError`
  (key/model/URL sai: thử lại chỉ tốn thời gian);
* ``408/429/5xx``, timeout, lỗi kết nối → thử lại tối đa ``max_retries`` lần
  với backoff ngắn;
* tổng thời gian (kể cả các lần thử lại và backoff) không vượt
  ``total_budget`` giây: timeout của request cuối được cắt theo thời gian còn
  lại, hết ngân sách thì ném :class:`LLMBudgetExceeded`;
* provider cần key mà key rỗng → báo lỗi ngay lúc gọi, không gửi request.

Không bao giờ ghi API key vào log hay thông báo lỗi.
"""

from __future__ import annotations

import logging
import os
import re
import time
from urllib.parse import urlparse

from .errors import safe_error_summary

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Lỗi chung khi gọi LLM; ``error_type`` dùng cho báo cáo eval."""

    error_type = "error"


class LLMConfigError(LLMError):
    """Cấu hình sai (thiếu key, HTTP 400/401/403/404): không thử lại."""

    error_type = "config"


class LLMTimeoutError(LLMError):
    error_type = "timeout"


class LLMConnectionError(LLMError):
    error_type = "connection"


class LLMRateLimitError(LLMError):
    error_type = "rate_limit"


class LLMServerError(LLMError):
    error_type = "server"


class LLMBudgetExceeded(LLMError):
    """Hết ngân sách thời gian ``total_budget``."""

    error_type = "budget"


_NO_RETRY_STATUS = {400, 401, 403, 404}
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "0.0.0.0", "::1", "host.docker.internal"}


def _needs_api_key(base_url: str) -> bool:
    """Endpoint cloud cần key; Ollama/vLLM/LM Studio chạy local thì không."""
    host = (urlparse(base_url).hostname or "").lower()
    return host not in _LOCAL_HOSTS and not host.endswith(".local")


def _redact(text: str, api_key: str = "") -> str:
    """Bỏ mọi thứ giống API key khỏi thông báo lỗi trước khi log/hiển thị."""
    text = text or ""
    if api_key:
        text = text.replace(api_key, "***")
    text = re.sub(r"sk-[A-Za-z0-9_\-*]{4,}", "sk-***", text)
    text = re.sub(r"(?i)(bearer\s+)\S+", r"\1***", text)
    return text


class OpenAICompatibleClient:
    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "",
        temperature: float = 0.1,
        max_tokens: int = 700,
        timeout: float = 20,
        max_retries: int = 1,
        retry_backoff: float = 0.5,
        total_budget: float = 25.0,
        fail_fast: bool = True,
        require_key: bool | None = None,
    ) -> None:
        import requests

        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff = max(0.0, float(retry_backoff))
        self.total_budget = float(total_budget)
        self.fail_fast = fail_fast
        self._requests = requests
        if require_key is None:
            require_key = _needs_api_key(self.base_url)
        # Kiểm tra cấu hình ngay khi khởi tạo: thiếu key thì không gửi request
        # nào cả, answerer fallback extractive tức thì.
        self.config_error = ""
        if require_key and not self.api_key:
            self.config_error = (
                "Thiếu API key cho LLM (LEGAL_RAG_LLM_API_KEY) — dùng trích xuất offline."
            )
            logger.warning("LLM %s: %s", self.model, self.config_error)

    @property
    def name(self) -> str:
        return self.model

    def _timeout_exc(self) -> tuple[type[BaseException], ...]:
        exc = getattr(getattr(self._requests, "exceptions", None), "Timeout", None)
        return (TimeoutError,) + ((exc,) if isinstance(exc, type) else ())

    def chat(self, system: str, user: str) -> str:
        if self.config_error:
            raise LLMConfigError(self.config_error)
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
        start = time.monotonic()
        attempts = self.max_retries + 1
        last_err: LLMError | None = None
        timeout_types = self._timeout_exc()
        for attempt in range(attempts):
            remaining = self.total_budget - (time.monotonic() - start)
            if remaining <= 0:
                raise LLMBudgetExceeded(
                    f"Hết ngân sách {self.total_budget:g} s cho LLM"
                    + (f" (lỗi trước: {last_err})" if last_err else "")
                )
            req_timeout = min(self.timeout, remaining)
            try:
                resp = self._requests.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=req_timeout,
                )
            except timeout_types:
                last_err = LLMTimeoutError(f"Hết thời gian chờ LLM sau {req_timeout:.1f} s")
                logger.warning("Gọi LLM thất bại (lần %d): %s", attempt + 1, safe_error_summary(last_err))
            except Exception as exc:  # noqa: BLE001 - lỗi mạng/transport
                last_err = LLMConnectionError(
                    f"Không kết nối được LLM: {_redact(str(exc), self.api_key)[:200]}"
                )
                logger.warning("Gọi LLM thất bại (lần %d): %s", attempt + 1, safe_error_summary(last_err))
            else:
                status = int(getattr(resp, "status_code", 0) or 0)
                if status < 400:
                    try:
                        data = resp.json()
                        return data["choices"][0]["message"]["content"].strip()
                    except Exception as exc:  # noqa: BLE001
                        raise LLMError(f"Phản hồi LLM không hợp lệ: {type(exc).__name__}") from None
                body = _redact(getattr(resp, "text", "") or "", self.api_key)[:200]
                if status in _NO_RETRY_STATUS and self.fail_fast:
                    # Không kèm body của 401/403: OpenAI có thể lặp lại một phần key.
                    detail = "" if status in (401, 403) else f": {body}"
                    raise LLMConfigError(
                        f"LLM trả về HTTP {status} (key/model/URL sai) — không thử lại{detail}"
                    )
                if status == 429:
                    last_err = LLMRateLimitError(f"LLM trả về HTTP 429 (giới hạn tần suất): {body}")
                elif status == 408 or status >= 500:
                    last_err = LLMServerError(f"LLM trả về HTTP {status}: {body}")
                elif status in _NO_RETRY_STATUS:  # fail_fast=False: vẫn thử lại
                    last_err = LLMConfigError(f"LLM trả về HTTP {status}")
                else:
                    raise LLMError(f"LLM trả về HTTP {status}: {body}")
                logger.warning("Gọi LLM thất bại (lần %d): %s", attempt + 1, safe_error_summary(last_err))
            if attempt < attempts - 1:
                backoff = self.retry_backoff * (attempt + 1)
                if (time.monotonic() - start) + backoff >= self.total_budget:
                    raise LLMBudgetExceeded(
                        f"Hết ngân sách {self.total_budget:g} s cho LLM (lỗi trước: {last_err})"
                    )
                time.sleep(backoff)
        assert last_err is not None
        raise last_err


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
        max_retries=settings.llm_max_retries,
        retry_backoff=settings.llm_retry_backoff,
        total_budget=settings.llm_total_budget,
        fail_fast=settings.llm_fail_fast,
        require_key=False if provider == "ollama" else None,
    )
