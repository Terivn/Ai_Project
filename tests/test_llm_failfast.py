"""Kiểm thử #4 (W1-C4): LLM fail-fast + ngân sách thời gian, dùng HTTP giả (không gọi mạng)."""

from __future__ import annotations

import json
import logging
import threading
import time

import pytest

from legal_rag.eval import Evaluator
from legal_rag.generate import llm as llm_module
from legal_rag.generate.answerer import RAGAnswerer
from legal_rag.generate.llm import (
    LLMBudgetExceeded,
    LLMConfigError,
    LLMRateLimitError,
    LLMTimeoutError,
    OpenAICompatibleClient,
    build_llm,
)

KEY = "sk-test-SECRET-1234567890"


class _Resp:
    def __init__(self, status: int, text: str = "", content: str = "ok [S1]"):
        self.status_code = status
        self.text = text
        self._content = content

    def json(self):
        return {"choices": [{"message": {"content": self._content}}]}


class _Transport:
    """Trả lần lượt các phản hồi/ngoại lệ đã định sẵn; ghi lại timeout mỗi lần gọi."""

    def __init__(self, *script):
        self.script = list(script)
        self.calls = 0
        self.timeouts: list[float] = []

    def post(self, url, **kwargs):
        self.calls += 1
        self.timeouts.append(kwargs.get("timeout"))
        item = self.script.pop(0) if self.script else _Resp(200)
        if isinstance(item, BaseException):
            raise item
        return item


def _client(transport, **kw) -> OpenAICompatibleClient:
    params = dict(base_url="https://api.example.test/v1", model="fake", api_key=KEY)
    params.update(kw)
    client = OpenAICompatibleClient(**params)
    client._requests = transport
    return client


@pytest.fixture
def no_sleep(monkeypatch):
    slept: list[float] = []
    monkeypatch.setattr(llm_module.time, "sleep", slept.append)
    return slept


def test_401_fails_fast_without_retry_or_sleep(no_sleep):
    transport = _Transport(_Resp(401, text=f"Incorrect API key provided: {KEY[:12]}***"))
    client = _client(transport, max_retries=3)
    t0 = time.perf_counter()
    with pytest.raises(LLMConfigError) as err:
        client.chat("s", "u")
    assert time.perf_counter() - t0 < 1.0
    assert transport.calls == 1
    assert no_sleep == []
    assert KEY not in str(err.value) and "sk-test" not in str(err.value)


@pytest.mark.parametrize("status", [400, 403, 404])
def test_other_config_errors_are_not_retried(status, no_sleep):
    transport = _Transport(_Resp(status, text=f"bad request Bearer {KEY}"))
    with pytest.raises(LLMConfigError) as err:
        _client(transport).chat("s", "u")
    assert transport.calls == 1
    assert KEY not in str(err.value)


def test_429_is_retried_once_then_succeeds(no_sleep):
    transport = _Transport(_Resp(429, text="slow down"), _Resp(200, content="Trả lời [S1]"))
    assert _client(transport).chat("s", "u") == "Trả lời [S1]"
    assert transport.calls == 2
    assert no_sleep == [0.5]


def test_429_twice_raises_rate_limit(no_sleep):
    transport = _Transport(_Resp(429), _Resp(429), _Resp(200))
    with pytest.raises(LLMRateLimitError):
        _client(transport, max_retries=1).chat("s", "u")
    assert transport.calls == 2  # max_retries=1 → tối đa 2 lần gọi


def test_5xx_and_timeout_are_retryable(no_sleep):
    transport = _Transport(_Resp(503), _Resp(200, content="x"))
    assert _client(transport).chat("s", "u") == "x"
    transport = _Transport(TimeoutError("t"), _Resp(200, content="y"))
    assert _client(transport).chat("s", "u") == "y"


def test_total_budget_caps_last_request_timeout(monkeypatch):
    """Timeout mỗi request 20 s, ngân sách 25 s: lần 2 chỉ còn 4,5 s, tổng không quá 25 s."""
    clock = {"t": 1000.0}
    monkeypatch.setattr(llm_module.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(llm_module.time, "sleep", lambda s: clock.__setitem__("t", clock["t"] + s))

    class _Slow(_Transport):
        def post(self, url, **kwargs):
            self.calls += 1
            self.timeouts.append(kwargs["timeout"])
            clock["t"] += kwargs["timeout"]  # request treo đến hết timeout
            raise TimeoutError("treo")

    transport = _Slow()
    client = _client(transport, timeout=20, total_budget=25, max_retries=3, retry_backoff=0.5)
    with pytest.raises((LLMTimeoutError, LLMBudgetExceeded)):
        client.chat("s", "u")
    assert transport.timeouts == [20, pytest.approx(4.5)]
    assert clock["t"] - 1000.0 <= 25.0 + 1e-9


def test_missing_key_for_cloud_provider_fails_before_any_request(no_sleep, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    transport = _Transport()
    client = _client(transport, api_key="")
    with pytest.raises(LLMConfigError):
        client.chat("s", "u")
    assert transport.calls == 0


def test_missing_key_is_detected_at_init(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    cloud = OpenAICompatibleClient(base_url="https://api.openai.com/v1", model="m")
    local = OpenAICompatibleClient(base_url="http://localhost:11434/v1", model="m")
    assert "API key" in cloud.config_error
    assert local.config_error == ""


def test_build_llm_passes_budget_settings(mini_rag):
    settings, _ = mini_rag
    settings.llm_provider = "openai"
    settings.llm_api_key = KEY
    settings.llm_timeout = 7
    settings.llm_total_budget = 9.0
    settings.llm_max_retries = 0
    client = build_llm(settings)
    assert (client.timeout, client.total_budget, client.max_retries) == (7, 9.0, 0)
    settings.llm_provider = "ollama"
    settings.llm_api_key = ""
    assert build_llm(settings).config_error == ""  # Ollama không cần key


def test_answerer_falls_back_fast_on_401_and_reports_type(mini_rag, no_sleep, caplog):
    settings, index = mini_rag
    answerer = RAGAnswerer(settings, index=index)
    answerer.llm = _client(_Transport(_Resp(401, text=KEY)))
    caplog.set_level(logging.WARNING)
    t0 = time.perf_counter()
    ans = answerer.ask("Lao động nữ được nghỉ thai sản bao lâu?")
    assert time.perf_counter() - t0 < 1.0
    assert ans.mode == "extractive"
    assert ans.llm_fallback is True and ans.llm_used is False
    assert ans.llm_error_type == "config"
    assert ans.evidence_sufficient and "06 tháng" in ans.answer
    assert KEY not in caplog.text and KEY not in " ".join(ans.warnings)


def test_eval_report_has_fallback_count_error_type_and_llm_time(mini_rag, no_sleep):
    settings, index = mini_rag
    ev = Evaluator(settings, index=index)
    ev.answerer.llm = _client(_Transport(*[_Resp(401) for _ in range(5)]))
    rows = [
        {"id": "q1", "question": "Lao động nữ được nghỉ thai sản bao lâu?",
         "doc_id": index.docs[0].doc_id, "gold_articles": ["1"], "answer_contains": ["06 tháng"]},
    ]
    report = ev.evaluate(rows, progress=False)
    gen = report["generation"]
    assert gen["llm_fallback_count"] == 1
    assert gen["llm_error_type"] == {"config": 1}
    assert set(gen["llm_total_ms"]) == {"mean", "p50", "p95"}
    assert report["per_question"][0]["llm_error_type"] == "config"


# --------------------------------------------------------------------------
# Review #33 (B) R-01: không đưa body phản hồi của nhà cung cấp vào lỗi/log.
# --------------------------------------------------------------------------
BODY_SECRET = "SECRET-BODY-91c2 account=org-demo"


@pytest.mark.parametrize("status", [400, 404, 429, 500, 418])
def test_loi_http_khong_mang_body_phan_hoi(status, no_sleep, caplog):
    from legal_rag.generate.errors import safe_error_summary
    from legal_rag.generate.llm import LLMError

    transport = _Transport(*[_Resp(status, text=f'{{"error": "{BODY_SECRET}"}}')] * 3)
    client = _client(transport, max_retries=1)
    with caplog.at_level(logging.DEBUG), pytest.raises(LLMError) as err:
        client.chat("s", "u")
    assert "SECRET-BODY" not in str(err.value)
    assert "SECRET-BODY" not in caplog.text
    if not isinstance(err.value, LLMBudgetExceeded):
        assert getattr(err.value, "status", None) == status
        assert f"HTTP {status}" in safe_error_summary(err.value)


def test_loi_ket_noi_khong_mang_thong_bao_goc(no_sleep, caplog):
    from legal_rag.generate.llm import LLMError

    boom = ConnectionError(f"proxy http://user:{BODY_SECRET}@proxy.invalid refused")
    client = _client(_Transport(boom, boom), max_retries=1)
    with caplog.at_level(logging.DEBUG), pytest.raises(LLMError) as err:
        client.chat("s", "u")
    assert "SECRET-BODY" not in str(err.value) and "SECRET-BODY" not in caplog.text
    assert "ConnectionError" in str(err.value)


# ----------------------------------------- review #35 (B) R-01: deadline tổng thật sự
class _Drip:
    """HTTP 200 với body nhỏ giọt: mỗi khối đến trước read timeout của requests,
    nhưng cả body kéo dài ``n * gap`` giây (requests không tự cắt trường hợp này)."""

    status_code = 200

    def __init__(self, n: int, gap: float):
        self.n, self.gap = n, gap
        self.sent = 0
        self.closed = False

    def iter_content(self, chunk_size=8192):
        for _ in range(self.n):
            threading.Event().wait(self.gap)
            self.sent += 1
            yield b" "  # khoảng trắng hợp lệ trước JSON
        yield json.dumps({"choices": [{"message": {"content": "x [S1]"}}]}).encode("utf-8")

    def close(self):
        self.closed = True


class _Hang(_Transport):
    """Máy chủ nhận kết nối rồi treo: post() không trả về trong 3 s."""

    def post(self, url, **kwargs):
        self.calls += 1
        self.timeouts.append(kwargs.get("timeout"))
        threading.Event().wait(3)
        return _Resp(200)


def test_r01_body_nho_giot_khong_vuot_tong_ngan_sach(no_sleep):
    drip = _Drip(n=200, gap=0.02)  # ~4 s nếu đọc hết
    client = _client(_Transport(drip, drip), timeout=10, total_budget=0.3, max_retries=1)
    t0 = time.perf_counter()
    with pytest.raises((LLMTimeoutError, LLMBudgetExceeded)):
        client.chat("s", "u")
    assert time.perf_counter() - t0 < 0.3 + 0.5
    # Thread nền dừng đọc và đóng kết nối ngay sau hạn, không đọc hết 4 s.
    threading.Event().wait(0.2)
    assert drip.closed and drip.sent < 200


def test_r01_request_treo_khong_vuot_tong_ngan_sach(no_sleep):
    transport = _Hang()
    client = _client(transport, timeout=10, total_budget=0.3, max_retries=2)
    t0 = time.perf_counter()
    with pytest.raises((LLMTimeoutError, LLMBudgetExceeded)):
        client.chat("s", "u")
    assert time.perf_counter() - t0 < 0.3 + 0.5
    assert transport.calls == 1 and transport.timeouts == [pytest.approx(0.3, abs=0.05)]


def test_r01_answerer_fallback_extractive_khi_het_han(mini_rag, no_sleep):
    settings, index = mini_rag
    answerer = RAGAnswerer(settings, index=index)
    answerer.llm = _client(_Hang(), timeout=10, total_budget=0.3, max_retries=1)
    t0 = time.perf_counter()
    ans = answerer.ask("Lao động nữ được nghỉ thai sản bao lâu?")
    assert time.perf_counter() - t0 < 0.3 + 1.0
    assert ans.mode == "extractive" and ans.llm_fallback is True
    assert ans.llm_error_type in {"timeout", "budget"}
    assert ans.evidence_sufficient and "06 tháng" in ans.answer


def test_r01_body_doc_theo_khoi_van_tra_loi_binh_thuong(no_sleep):
    resp = _Drip(n=3, gap=0.0)
    transport = _Transport(resp)
    assert _client(transport).chat("s", "u") == "x [S1]"
    assert resp.closed and transport.calls == 1



# ---------------------------------------- review #35 (B) R-01a: lỗi transport khi đọc body
class _BrokenBody:
    """HTTP 200, đọc được một khối rồi ``iter_content`` ném lỗi (mất kết nối giữa chừng)."""

    status_code = 200

    def __init__(self, exc: BaseException):
        self.exc = exc
        self.closed = False

    def iter_content(self, chunk_size=8192):
        yield b'{"choices": '
        raise self.exc

    def close(self):
        self.closed = True


def _transport_errors():
    requests = pytest.importorskip("requests")
    ex = requests.exceptions
    return [
        ex.ConnectionError("Read timed out. host=api.example.test"),
        ex.ChunkedEncodingError("Connection broken: IncompleteRead"),
        ex.ReadTimeout("read timeout"),
    ]


@pytest.mark.parametrize("exc", _transport_errors(), ids=lambda e: type(e).__name__)
def test_r01a_loi_transport_khi_doc_body_duoc_thu_lai(exc, no_sleep):
    broken = _BrokenBody(exc)
    transport = _Transport(broken, _Resp(200, content="Trả lời [S1]"))
    t0 = time.perf_counter()
    assert _client(transport, max_retries=1, total_budget=5).chat("s", "u") == "Trả lời [S1]"
    assert transport.calls == 2
    assert no_sleep == [0.5]
    assert time.perf_counter() - t0 < 5
    assert broken.closed


def test_r01a_het_luot_thu_lai_bao_loi_ket_noi_khong_phai_body_hong(no_sleep, caplog):
    requests = pytest.importorskip("requests")
    err = requests.exceptions.ConnectionError(f"reset by peer Bearer {KEY}")
    transport = _Transport(_BrokenBody(err), _BrokenBody(err))
    with caplog.at_level(logging.WARNING):
        with pytest.raises(llm_module.LLMConnectionError) as info:
            _client(transport, max_retries=1).chat("s", "u")
    assert transport.calls == 2
    assert "không hợp lệ" not in str(info.value)
    assert KEY not in str(info.value) and KEY not in caplog.text


class _BadJson:
    status_code = 200

    def iter_content(self, chunk_size=8192):
        yield b"<html>not json</html>"

    def close(self):
        pass


def test_r01a_body_khong_phai_json_van_khong_thu_lai(no_sleep):
    transport = _Transport(_BadJson(), _Resp(200))
    with pytest.raises(llm_module.LLMError) as info:
        _client(transport, max_retries=2).chat("s", "u")
    assert "không hợp lệ" in str(info.value)
    assert transport.calls == 1 and no_sleep == []
