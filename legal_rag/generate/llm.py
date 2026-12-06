"""Client gọi LLM tương thích OpenAI (OpenAI, DeepSeek, Ollama, vLLM, LM Studio).

Chính sách lỗi (#4, W1-C4) — demo không bao giờ phải chờ LLM quá lâu:

* ``400/401/403/404`` → **không thử lại**, ném :class:`LLMConfigError`
  (key/model/URL sai: thử lại chỉ tốn thời gian);
* ``408/429/5xx``, timeout, lỗi kết nối → thử lại tối đa ``max_retries`` lần
  với backoff ngắn;
* tổng thời gian (kể cả các lần thử lại và backoff) không vượt
  ``total_budget`` giây: timeout của request cuối được cắt theo thời gian còn
  lại, hết ngân sách thì ném :class:`LLMBudgetExceeded`;
* mỗi request bị giới hạn theo **đồng hồ thực** (``timeout`` hoặc phần ngân
  sách còn lại, lấy giá trị nhỏ hơn), kể cả khi máy chủ trả body nhỏ giọt:
  ``requests`` chỉ giới hạn thời gian kết nối và khoảng lặng giữa hai lần nhận
  dữ liệu, không giới hạn tổng thời gian một request (review #35 R-01);
* provider cần key mà key rỗng → báo lỗi ngay lúc gọi, không gửi request.

Không bao giờ ghi API key vào log hay thông báo lỗi.
"""

from __future__ import annotations

import json
import logging
import os
import threading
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


def _http_error(cls: type[LLMError], status: int, note: str) -> LLMError:
    """Lỗi HTTP chỉ mang mã trạng thái, không mang body phản hồi."""
    err = cls(f"LLM trả về HTTP {status}" + (f" {note}" if note else ""))
    err.status = status
    return err


class _RequestExpired(Exception):
    """Request chưa xong khi hết thời hạn của lần gọi (nội bộ)."""


def _read_json_before(resp, deadline: float, cancel: threading.Event):
    """Đọc body JSON theo từng khối, dừng khi quá ``deadline`` hoặc bị huỷ.

    Response giả trong test (không có ``iter_content``) đọc bằng ``json()``.
    """
    iter_content = getattr(resp, "iter_content", None)
    if iter_content is None:
        return resp.json()
    chunks: list[bytes] = []
    for chunk in iter_content(chunk_size=8192):
        if cancel.is_set() or time.monotonic() > deadline:
            raise _RequestExpired()
        if chunk:
            chunks.append(chunk)
    return json.loads(b"".join(chunks))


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
        # Số token của lần gọi thành công gần nhất, đọc từ ``usage`` của phản hồi
        # (chuẩn OpenAI; Ollama cũng trả). ``None`` khi nhà cung cấp không trả.
        # Dùng cho chi phí ước tính của báo cáo cuối (#6); không chứa nội dung.
        self.last_usage: dict[str, int] | None = None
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

    def _transport_exc(self) -> tuple[type[BaseException], ...]:
        """Lỗi mạng/transport: ``OSError`` và ``requests.exceptions.RequestException``
        (ConnectionError, ChunkedEncodingError, ReadTimeout…)."""
        exc = getattr(getattr(self._requests, "exceptions", None), "RequestException", None)
        return (OSError,) + ((exc,) if isinstance(exc, type) else ())

    def _send(self, url: str, headers: dict, payload: dict, limit: float):
        """Gửi một request, đọc xong body trong tối đa ``limit`` giây đồng hồ thực.

        Request chạy trong thread nền (daemon); luồng gọi chỉ chờ ``limit`` giây
        rồi ném :class:`_RequestExpired`. Thread nền đọc body theo khối và tự dừng,
        đóng kết nối, ngay khối kế tiếp sau thời hạn; nếu máy chủ im lặng thì
        timeout đọc của ``requests`` (cũng bằng ``limit``) kết thúc nó.
        Trả ``(status, data)``; ``data`` là JSON đã parse khi status < 400.
        """
        deadline = time.monotonic() + limit
        cancel = threading.Event()
        done = threading.Event()
        box: dict = {}
        transport_errors = self._transport_exc()

        def work() -> None:
            resp = None
            try:
                resp = self._requests.post(
                    url, headers=headers, json=payload, timeout=limit, stream=True
                )
                status = int(getattr(resp, "status_code", 0) or 0)
                box["status"] = status
                if status < 400:
                    try:
                        box["data"] = _read_json_before(resp, deadline, cancel)
                    except _RequestExpired:
                        raise
                    except transport_errors:
                        # Mất kết nối/hết thời gian khi đang đọc body là lỗi transport,
                        # không phải body hỏng: đưa về chính sách thử lại (#35 R-01a).
                        raise
                    except Exception as exc:  # noqa: BLE001 - body hỏng (JSON/schema)
                        box["bad_body"] = type(exc).__name__
            except BaseException as exc:  # noqa: BLE001 - chuyển sang luồng gọi
                box["exc"] = exc
            finally:
                close = getattr(resp, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:  # noqa: BLE001
                        pass
                done.set()

        threading.Thread(target=work, name="llm-request", daemon=True).start()
        if not done.wait(max(0.0, limit)):
            cancel.set()
            raise _RequestExpired()
        if "exc" in box:
            raise box["exc"]
        if "bad_body" in box:
            raise LLMError(f"Phản hồi LLM không hợp lệ: {box['bad_body']}")
        return box["status"], box.get("data")

    def chat(self, system: str, user: str) -> str:
        self.last_usage = None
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
                status, data = self._send(
                    f"{self.base_url}/chat/completions", headers, payload, req_timeout
                )
            except LLMError:
                raise
            except (_RequestExpired, *timeout_types):
                last_err = LLMTimeoutError(f"Hết thời gian chờ LLM sau {req_timeout:.1f} s")
                logger.warning("Gọi LLM thất bại (lần %d): %s", attempt + 1, safe_error_summary(last_err))
            except Exception as exc:  # noqa: BLE001 - lỗi mạng/transport
                # Chỉ giữ tên lớp lỗi transport, không giữ thông báo gốc (#33 R-01).
                last_err = LLMConnectionError(f"Không kết nối được LLM ({type(exc).__name__})")
                logger.warning("Gọi LLM thất bại (lần %d): %s", attempt + 1, safe_error_summary(last_err))
            else:
                if status < 400:
                    try:
                        content = data["choices"][0]["message"]["content"].strip()
                    except Exception as exc:  # noqa: BLE001
                        raise LLMError(f"Phản hồi LLM không hợp lệ: {type(exc).__name__}") from None
                    self.last_usage = _usage(data)
                    return content
                # Không kèm body phản hồi vào lỗi ở **mọi** mã HTTP: body có thể
                # chứa thông tin tài khoản hoặc một phần key (#33 R-01). Lỗi chỉ
                # mang mã HTTP (thuộc tính ``status``) và mô tả cố định.
                if status in _NO_RETRY_STATUS and self.fail_fast:
                    raise _http_error(
                        LLMConfigError, status, "(key/model/URL sai) — không thử lại"
                    )
                if status == 429:
                    last_err = _http_error(LLMRateLimitError, status, "(giới hạn tần suất)")
                elif status == 408 or status >= 500:
                    last_err = _http_error(LLMServerError, status, "(lỗi phía máy chủ)")
                elif status in _NO_RETRY_STATUS:  # fail_fast=False: vẫn thử lại
                    last_err = _http_error(LLMConfigError, status, "(key/model/URL sai)")
                else:
                    raise _http_error(LLMError, status, "")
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


def _usage(data) -> dict[str, int] | None:
    """``usage.prompt_tokens`` / ``usage.completion_tokens`` của phản hồi, nếu có và hợp lệ."""
    usage = data.get("usage") if isinstance(data, dict) else None
    if not isinstance(usage, dict):
        return None
    out: dict[str, int] = {}
    for key in ("prompt_tokens", "completion_tokens"):
        value = usage.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            return None
        out[key] = int(value)
    return out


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
