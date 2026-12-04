"""Kiểm thử tích hợp: ingest → build-index → hỏi đáp → API.

Dùng ``HashingEmbedder`` thay cho mô hình neural để test nhanh, không cần tải
mạng. Đây cũng chính là chế độ fallback của hệ thống trong CI.
"""

import threading

import pytest
from fastapi.testclient import TestClient

from legal_rag.api.app import create_app
from legal_rag.config import default_settings
from legal_rag.generate.answerer import RAGAnswerer
from legal_rag.generate.llm import LLMError, OpenAICompatibleClient
from legal_rag.index import HashingEmbedder, LegalIndex
from legal_rag.ingest.pipeline import ingest
from legal_rag.types import Answer

LAO_DONG = """LUẬT LAO ĐỘNG 2019

Chương I. NHỮNG QUY ĐỊNH CHUNG

Điều 1. Nghỉ thai sản

1. Lao động nữ được nghỉ thai sản trước và sau khi sinh con là 06 tháng; thời gian nghỉ trước khi sinh không quá 02 tháng.
2. Trong thời gian nghỉ thai sản, lao động nữ được hưởng chế độ thai sản theo quy định của pháp luật về bảo hiểm xã hội.
3. Hết thời gian nghỉ thai sản, nếu có yêu cầu, lao động nữ được nghỉ thêm một thời gian không quá 06 tháng.

Điều 2. Trách nhiệm của người sử dụng lao động

1. Người sử dụng lao động có trách nhiệm bảo đảm quyền lợi của lao động nữ theo quy định của pháp luật.
2. Nghiêm cấm hành vi phân biệt đối xử trong tuyển dụng và trả lương.
"""

DAT_DAI = """LUẬT ĐẤT ĐAI 2024

Chương I. QUY ĐỊNH CHUNG

Điều 1. Phạm vi điều chỉnh

1. Luật này quy định về chế độ sở hữu, quyền và nghĩa vụ của người sử dụng đất.
2. Luật này áp dụng đối với cơ quan nhà nước, tổ chức, hộ gia đình và cá nhân.

Điều 2. Đối tượng áp dụng

1. Cơ quan nhà nước thực hiện quyền đại diện chủ sở hữu về đất đai.
2. Người sử dụng đất gồm tổ chức trong nước, hộ gia đình, cá nhân và cộng đồng dân cư.
"""

QUESTION = "Lao động nữ được nghỉ thai sản bao lâu?"


def _settings(tmp_path):
    return default_settings(
        root_dir=tmp_path,
        data_dir=tmp_path / "data",
        raw_dir=tmp_path / "raw",
        corpus_dir=tmp_path / "data" / "corpus",
        index_dir=tmp_path / "data" / "index",
        eval_dir=tmp_path / "data" / "eval",
        embedder="hashing",
        hashing_dim=256,
        top_k_final=5,
        min_confidence=0.45,
    )


def _ingest_mini_corpus(tmp_path, settings):
    settings.raw_dir.mkdir(parents=True, exist_ok=True)
    (settings.raw_dir / "lao-dong.txt").write_text(LAO_DONG, encoding="utf-8")
    (settings.raw_dir / "dat-dai.txt").write_text(DAT_DAI, encoding="utf-8")
    return ingest([settings.raw_dir], settings)


def test_ingest_build_answer_and_api(tmp_path):
    settings = _settings(tmp_path)
    docs, _, report = _ingest_mini_corpus(tmp_path, settings)
    assert report.documents == 2
    assert report.chunks >= 2
    assert all(row["articles"] == 2 for row in report.per_document)
    assert any(doc.title.lower().startswith("luật lao động") for doc in docs)

    index = LegalIndex.build(
        settings, embedder=HashingEmbedder(settings.hashing_dim), progress=False
    )
    assert len(index.chunks) == report.chunks
    assert index.dense is not None and index.dense.n == len(index.chunks)

    answerer = RAGAnswerer(settings, index=index)
    answer = answerer.ask(QUESTION)
    assert answer.mode == "extractive"
    assert answer.evidence_sufficient
    assert "06 tháng" in answer.answer
    assert answer.citations
    assert answer.citations[0].article_no == "1"
    assert "Nghỉ thai sản" in answer.citations[0].article_title

    # Chỉ mục tự chứa: nạp lại từ đĩa với đúng embedder.
    reloaded = LegalIndex.load(settings, embedder=HashingEmbedder(settings.hashing_dim))
    assert len(reloaded.chunks) == len(index.chunks)
    answer2 = RAGAnswerer(settings, index=reloaded).ask(QUESTION)
    assert "06 tháng" in answer2.answer

    # Lọc theo văn bản.
    lao_doc = next(d for d in reloaded.docs if "Lao" in d.title)
    result = reloaded.search("nghỉ thai sản", doc_ids=[lao_doc.doc_id], top_k=3)
    assert result.chunks
    assert all(c.chunk.doc_id == lao_doc.doc_id for c in result.chunks)

    # API dùng cùng chỉ mục nhỏ.
    client = TestClient(create_app(settings))
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["index_ready"] is True

    documents = client.get("/documents").json()
    assert len(documents) == 2

    asked = client.post("/ask", json={"question": QUESTION, "top_k": 5})
    assert asked.status_code == 200
    body = asked.json()
    assert "06 tháng" in body["answer"]
    assert body["citations"][0]["article_no"] == "1"

    searched = client.post("/search", json={"query": "thai sản", "top_k": 3})
    assert searched.status_code == 200
    assert searched.json()["results"]


def _run_with_timeout(fn, timeout=5.0):
    """Chạy ``fn`` trong luồng daemon và trả kết quả, tránh treo cả pytest."""
    result: dict = {}

    def _target():
        try:
            result["value"] = fn()
        except BaseException as exc:  # pragma: no cover - chỉ chạy khi lỗi
            result["error"] = exc

    thread = threading.Thread(target=_target, daemon=True)
    thread.start()
    thread.join(timeout)
    assert not thread.is_alive(), f"request bị treo quá {timeout} giây"
    assert "error" not in result, result.get("error")
    return result["value"]


def test_first_ask_without_health_does_not_deadlock(tmp_path):
    """``/ask`` là request đầu tiên (không qua ``/health``) phải trả lời."""
    settings = _settings(tmp_path)
    _ingest_mini_corpus(tmp_path, settings)
    LegalIndex.build(
        settings, embedder=HashingEmbedder(settings.hashing_dim), progress=False
    )

    client = TestClient(create_app(settings))
    response = _run_with_timeout(
        lambda: client.post("/ask", json={"question": QUESTION, "top_k": 5})
    )

    assert response.status_code == 200
    body = response.json()
    assert "06 tháng" in body["answer"]
    assert body["citations"][0]["article_no"] == "1"


def test_health_before_ask_still_works(tmp_path):
    settings = _settings(tmp_path)
    _ingest_mini_corpus(tmp_path, settings)
    LegalIndex.build(
        settings, embedder=HashingEmbedder(settings.hashing_dim), progress=False
    )

    client = TestClient(create_app(settings))
    assert client.get("/health").status_code == 200
    asked = client.post("/ask", json={"question": QUESTION, "top_k": 5})
    assert asked.status_code == 200


class _FailLLM:
    """LLM giả luôn lỗi để kiểm tra đường fallback extractive."""

    name = "fail"

    def chat(self, system: str, user: str) -> str:
        raise LLMError("timeout giả lập")


def test_extractive_mode_is_not_marked_as_fallback(tmp_path):
    """Chế độ extractive cấu hình sẵn không phải fallback."""
    settings = _settings(tmp_path)
    _ingest_mini_corpus(tmp_path, settings)
    index = LegalIndex.build(
        settings, embedder=HashingEmbedder(settings.hashing_dim), progress=False
    )
    answer = RAGAnswerer(settings, index=index).ask(QUESTION)
    assert answer.mode == "extractive"
    assert answer.llm_fallback is False


def test_llm_error_marks_fallback(tmp_path):
    """Khi LLM lỗi, câu trả lời extractive phải bật cờ fallback."""
    settings = _settings(tmp_path)
    _ingest_mini_corpus(tmp_path, settings)
    index = LegalIndex.build(
        settings, embedder=HashingEmbedder(settings.hashing_dim), progress=False
    )
    answerer = RAGAnswerer(settings, index=index)
    answerer.llm = _FailLLM()
    answer = answerer.ask(QUESTION)
    assert answer.mode == "extractive"
    assert answer.llm_fallback is True
    assert answer.evidence_sufficient
    assert any("LLM không khả dụng" in w for w in answer.warnings)


def test_ask_offline_reports_mode_without_fallback(tmp_path):
    settings = _settings(tmp_path)
    _ingest_mini_corpus(tmp_path, settings)
    LegalIndex.build(
        settings, embedder=HashingEmbedder(settings.hashing_dim), progress=False
    )
    client = TestClient(create_app(settings))
    body = client.post("/ask?offline=1", json={"question": QUESTION}).json()
    assert body["mode"] == "extractive"
    assert body["llm_fallback"] is False
    assert body["debug"]["retrieved"][0]["text"]


class _CountingLLM:
    """LLM giả trả lời hợp lệ; đếm số lần thực sự được gọi."""

    name = "counting"

    def __init__(self) -> None:
        self.calls = 0

    def chat(self, system: str, user: str) -> str:
        self.calls += 1
        return "Lao động nữ được nghỉ thai sản 06 tháng [1]."


def test_offline_switch_skips_configured_llm(tmp_path):
    """Provider openai + offline=1: LLM không bị gọi; request sau vẫn dùng LLM."""
    settings = _settings(tmp_path)
    settings.llm_provider = "openai"
    settings.llm_api_key = "test-key"
    _ingest_mini_corpus(tmp_path, settings)
    index = LegalIndex.build(
        settings, embedder=HashingEmbedder(settings.hashing_dim), progress=False
    )

    app = create_app(settings)
    state = app.state.legal
    state._index = index
    fake = _CountingLLM()
    answerer = RAGAnswerer(settings, index=index)
    answerer.llm = fake
    state._answerer = answerer
    client = TestClient(app)

    first = client.post("/ask", json={"question": QUESTION}).json()
    assert first["mode"] == "llm:counting"
    assert fake.calls == 1

    offline = client.post("/ask?offline=1", json={"question": QUESTION}).json()
    assert offline["mode"] == "extractive"
    assert offline["llm_fallback"] is False
    assert fake.calls == 1  # offline không chạm LLM
    assert offline["citations"]

    again = client.post(
        "/ask", json={"question": "Lao động nữ nghỉ thai sản bao nhiêu tháng?"}
    ).json()
    assert again["mode"] == "llm:counting"
    assert fake.calls == 2
    # Settings/answerer dùng chung không bị mutate bởi request offline.
    assert answerer.settings.llm_provider == "openai"
    assert state._answerer is answerer


def test_offline_does_not_construct_default_llm_answerer(tmp_path):
    """Offline chọn nhánh trước, không khởi tạo answerer LLM mặc định."""
    settings = _settings(tmp_path)
    settings.llm_provider = "openai"  # thiếu key: provider mặc định có thể lỗi
    _ingest_mini_corpus(tmp_path, settings)
    LegalIndex.build(
        settings, embedder=HashingEmbedder(settings.hashing_dim), progress=False
    )

    app = create_app(settings)
    client = TestClient(app)
    body = client.post("/ask?offline=1", json={"question": QUESTION}).json()

    assert body["mode"] == "extractive"
    assert app.state.legal._answerer is None


class _TimeoutRequests:
    """Transport giả luôn timeout; ghi lại timeout/số lần gọi."""

    def __init__(self) -> None:
        self.calls = 0
        self.timeouts: list[int] = []

    def post(self, url, **kwargs):
        self.calls += 1
        self.timeouts.append(kwargs.get("timeout"))
        raise TimeoutError("timeout giả lập")


def test_llm_client_retries_before_raising(monkeypatch):
    """OpenAICompatibleClient thử lại max_retries+1 lần rồi mới raise LLMError."""
    slept: list[float] = []
    monkeypatch.setattr("legal_rag.generate.llm.time.sleep", slept.append)

    transport = _TimeoutRequests()
    client = OpenAICompatibleClient(
        base_url="http://example.invalid/v1",
        model="fake",
        timeout=5,
        max_retries=2,
    )
    client._requests = transport

    with pytest.raises(LLMError):
        client.chat("system", "user")

    assert transport.calls == 3
    assert transport.timeouts == [5, 5, 5]
    assert slept == [1.5, 3.0]


def test_api_returns_fallback_after_llm_retries_fail(tmp_path, monkeypatch):
    """/ask dùng client thật: timeout 3 lần → extractive + warning fallback."""
    slept: list[float] = []
    monkeypatch.setattr("legal_rag.generate.llm.time.sleep", slept.append)
    settings = _settings(tmp_path)
    settings.llm_provider = "openai"
    settings.llm_api_key = "test-key"
    _ingest_mini_corpus(tmp_path, settings)
    index = LegalIndex.build(
        settings, embedder=HashingEmbedder(settings.hashing_dim), progress=False
    )

    app = create_app(settings)
    state = app.state.legal
    state._index = index
    answerer = RAGAnswerer(settings, index=index)
    transport = _TimeoutRequests()
    client = OpenAICompatibleClient(
        base_url="http://example.invalid/v1",
        model="fake",
        timeout=5,
        max_retries=2,
    )
    client._requests = transport
    answerer.llm = client
    state._answerer = answerer

    response = TestClient(app).post("/ask", json={"question": QUESTION})
    body = response.json()

    # Đi đúng chuỗi retry → fallback của client thật, không phải LLM giả raise ngay.
    assert response.status_code == 200
    assert transport.calls == 3
    assert transport.timeouts == [5, 5, 5]
    assert slept == [1.5, 3.0]
    assert body["mode"] == "extractive"
    assert body["llm_fallback"] is True
    assert body["citations"]
    assert any("LLM không khả dụng" in w for w in body["warnings"])


def test_health_exposes_index_identity_and_llm_status(tmp_path):
    settings = _settings(tmp_path)
    _ingest_mini_corpus(tmp_path, settings)
    LegalIndex.build(
        settings, embedder=HashingEmbedder(settings.hashing_dim), progress=False
    )

    body = TestClient(create_app(settings)).get("/health").json()

    assert body["status"] == "ok"
    assert body["index_ready"] is True
    assert body["version"]
    assert body["index_version"]  # identity của chỉ mục, không phải app version
    assert body["mode"] == "extractive"
    assert body["llm_status"] == "offline"
    assert body["llm_verified"] is False
    assert body["documents"] >= 1
    assert body["chunks"] >= 1
    assert body["index_manifest"]["n_chunks"] == body["chunks"]


def test_health_missing_index_is_not_ready(tmp_path):
    settings = _settings(tmp_path)
    settings.index_dir.mkdir(parents=True, exist_ok=True)

    body = TestClient(create_app(settings)).get("/health").json()

    assert body["status"] == "index-missing"
    assert body["index_ready"] is False
    assert body["index_version"] == ""


def test_ask_missing_index_returns_503(tmp_path):
    settings = _settings(tmp_path)
    settings.index_dir.mkdir(parents=True, exist_ok=True)

    response = TestClient(create_app(settings)).post(
        "/ask", json={"question": QUESTION}
    )

    assert response.status_code == 503
    assert "build-index" in response.json()["detail"]


def test_health_marks_degraded_when_index_load_fails(tmp_path):
    settings = _settings(tmp_path)
    _ingest_mini_corpus(tmp_path, settings)
    LegalIndex.build(
        settings, embedder=HashingEmbedder(settings.hashing_dim), progress=False
    )
    app = create_app(settings)

    class _BrokenIndex:
        def stats(self):
            raise RuntimeError("file hỏng")

    app.state.legal._index = _BrokenIndex()
    body = TestClient(app).get("/health").json()

    assert body["status"] == "degraded"
    assert body["index_ready"] is False
    assert "file hỏng" in body["error"]


def test_health_openai_provider_is_configured_not_ready(tmp_path):
    settings = _settings(tmp_path)
    settings.llm_provider = "openai"
    settings.llm_api_key = ""
    _ingest_mini_corpus(tmp_path, settings)
    LegalIndex.build(
        settings, embedder=HashingEmbedder(settings.hashing_dim), progress=False
    )

    body = TestClient(create_app(settings)).get("/health").json()

    assert body["configured_provider"] == "openai"
    assert body["mode"] == "openai"
    assert body["llm_status"] == "unconfigured"
    assert body["llm_verified"] is False


def test_health_snapshot_identity_khong_doi_khi_manifest_tren_dia_doi(tmp_path):
    """Health dùng manifest đã chụp lúc load, không đọc lại đĩa."""
    import hashlib
    import json

    settings = _settings(tmp_path)
    _ingest_mini_corpus(tmp_path, settings)
    LegalIndex.build(
        settings, embedder=HashingEmbedder(settings.hashing_dim), progress=False
    )
    manifest_path = settings.index_dir / "manifest.json"
    original = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = hashlib.sha256(
        json.dumps(original, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:12]

    app = create_app(settings)
    first = TestClient(app).get("/health").json()
    assert first["index_version"] == expected

    # Thay manifest trên đĩa trong khi server vẫn phục vụ index cũ.
    changed = dict(original)
    changed["n_chunks"] = original["n_chunks"] + 999
    manifest_path.write_text(
        json.dumps(changed, ensure_ascii=False), encoding="utf-8"
    )

    second = TestClient(app).get("/health").json()
    assert second["index_version"] == expected
    assert second["index_version"] != hashlib.sha256(
        json.dumps(changed, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:12]
    assert second["index_manifest"]["n_chunks"] == original["n_chunks"]


def test_health_manifest_hong_truoc_load_bao_degraded(tmp_path):
    """Manifest hỏng: index vẫn nạp được nhưng health không được báo ok."""
    settings = _settings(tmp_path)
    _ingest_mini_corpus(tmp_path, settings)
    LegalIndex.build(
        settings, embedder=HashingEmbedder(settings.hashing_dim), progress=False
    )
    (settings.index_dir / "manifest.json").write_text("{hong", encoding="utf-8")

    body = TestClient(create_app(settings)).get("/health").json()

    assert body["status"] == "degraded"
    assert body["index_ready"] is False
    assert body["index_version"] == ""
    assert "manifest.json" in body["error"]


def test_health_env_only_openai_key_la_configured(tmp_path, monkeypatch):
    """OPENAI_API_KEY từ môi trường phải được coi là đã cấu hình, không lộ key."""
    monkeypatch.setenv("OPENAI_API_KEY", "env-only-key")
    settings = _settings(tmp_path)
    settings.llm_provider = "openai"
    settings.llm_api_key = ""
    _ingest_mini_corpus(tmp_path, settings)
    LegalIndex.build(
        settings, embedder=HashingEmbedder(settings.hashing_dim), progress=False
    )

    body = TestClient(create_app(settings)).get("/health").json()

    assert body["mode"] == "openai"
    assert body["llm_status"] == "configured"
    assert body["llm_verified"] is False
    assert "env-only-key" not in str(body)


def test_health_normalizes_offline_alias(tmp_path):
    settings = _settings(tmp_path)
    settings.llm_provider = "offline"
    _ingest_mini_corpus(tmp_path, settings)
    LegalIndex.build(
        settings, embedder=HashingEmbedder(settings.hashing_dim), progress=False
    )

    body = TestClient(create_app(settings)).get("/health").json()

    assert body["mode"] == "extractive"
    assert body["llm_status"] == "offline"


def test_ask_cache_tach_biet_offline(tmp_path):
    """Cache phải phân biệt request thường và ``?offline=1``."""
    settings = _settings(tmp_path)
    _ingest_mini_corpus(tmp_path, settings)
    LegalIndex.build(
        settings, embedder=HashingEmbedder(settings.hashing_dim), progress=False
    )
    client = TestClient(create_app(settings))

    first = client.post("/ask", json={"question": QUESTION}).json()
    second = client.post("/ask", json={"question": QUESTION}).json()
    offline = client.post("/ask?offline=1", json={"question": QUESTION}).json()

    assert first["cached"] is False
    assert second["cached"] is True
    # Không được lấy bản cache của request thường cho request offline.
    assert offline["cached"] is False
    assert client.get("/health").json()["cache"]["size"] == 2


class _FixedAnswerer:
    """Answerer giả trả latency cố định để kiểm tra contract cache."""

    def __init__(self, latency_ms: float = 1500.0) -> None:
        self.calls = 0
        self.latency_ms = latency_ms

    def ask(self, question: str, **_kwargs) -> Answer:
        self.calls += 1
        return Answer(
            question=question,
            answer="Câu trả lời giả lập.",
            confidence=0.9,
            evidence_sufficient=True,
            mode="extractive",
            latency_ms=self.latency_ms,
        )


def test_cache_hit_giu_latency_goc_va_bao_cache_age(tmp_path):
    """Hit trả latency sinh gốc + cache_age_ms; không sửa payload đã lưu (R-05)."""
    settings = _settings(tmp_path)
    app = create_app(settings)
    fake = _FixedAnswerer(latency_ms=1500.0)
    app.state.legal._answerer = fake
    client = TestClient(app)

    first = client.post("/ask", json={"question": QUESTION}).json()
    second = client.post("/ask", json={"question": QUESTION}).json()
    third = client.post("/ask", json={"question": QUESTION}).json()

    assert fake.calls == 1  # chỉ sinh một lần
    assert first["cached"] is False
    assert second["cached"] is True
    assert second["latency_ms"] == 1500.0  # vẫn là thời gian sinh gốc
    assert second["cache_age_ms"] >= 0
    assert third["latency_ms"] == 1500.0
    assert third["cache_age_ms"] >= second["cache_age_ms"]


def test_rate_limit_chung_quota_ask_va_search(tmp_path):
    """Một quota/IP cho /ask (miss + hit) và GET/POST /search (R-06)."""
    settings = _settings(tmp_path)
    _ingest_mini_corpus(tmp_path, settings)
    LegalIndex.build(
        settings, embedder=HashingEmbedder(settings.hashing_dim), progress=False
    )
    settings.rate_limit_per_minute = 3
    app = create_app(settings)
    client = TestClient(app)

    assert client.post("/ask", json={"question": QUESTION}).status_code == 200
    # Cache hit vẫn tính vào quota.
    assert client.post("/ask", json={"question": QUESTION}).status_code == 200
    assert client.get("/search", params={"q": QUESTION}).status_code == 200

    response = client.post("/search", json={"query": QUESTION})
    assert response.status_code == 429
    assert "Giới hạn" in response.json()["detail"]


def test_rate_limit_429_truoc_answerer_va_search(tmp_path, monkeypatch):
    """Request vượt hạn bị chặn trước khi gọi answerer/retrieval (R-06)."""
    import importlib

    settings = _settings(tmp_path)
    _ingest_mini_corpus(tmp_path, settings)
    LegalIndex.build(
        settings, embedder=HashingEmbedder(settings.hashing_dim), progress=False
    )
    settings.rate_limit_per_minute = 1
    app = create_app(settings)
    fake = _FixedAnswerer()
    app.state.legal._answerer = fake

    search_calls: list[int] = []
    app_module = importlib.import_module("legal_rag.api.app")
    monkeypatch.setattr(
        app_module,
        "_search",
        lambda *args, **kwargs: search_calls.append(1) or {"results": []},
    )

    client = TestClient(app)
    assert client.post("/ask", json={"question": QUESTION}).status_code == 200
    assert fake.calls == 1
    assert client.post("/ask", json={"question": QUESTION}).status_code == 429
    assert fake.calls == 1  # không gọi answerer, kể cả khi cache có thể hit

    # Cùng quota: IP này đã hết lượt nên /search cũng bị chặn trước retrieval.
    assert client.get("/search", params={"q": QUESTION}).status_code == 429
    assert client.post("/search", json={"query": QUESTION}).status_code == 429
    assert search_calls == []


def test_rate_limit_ip_khac_doc_lap(tmp_path):
    settings = _settings(tmp_path)
    _ingest_mini_corpus(tmp_path, settings)
    LegalIndex.build(
        settings, embedder=HashingEmbedder(settings.hashing_dim), progress=False
    )
    settings.rate_limit_per_minute = 1
    app = create_app(settings)
    client_a = TestClient(app, client=("10.10.0.1", 1000))
    client_b = TestClient(app, client=("10.10.0.2", 1000))

    assert client_a.post("/ask", json={"question": QUESTION}).status_code == 200
    assert client_a.post("/ask", json={"question": QUESTION}).status_code == 429
    # IP khác có cửa sổ riêng.
    assert client_b.post("/ask", json={"question": QUESTION}).status_code == 200


def test_rate_limit_reset_sau_60s_bang_dong_ho_gia(tmp_path):
    settings = _settings(tmp_path)
    _ingest_mini_corpus(tmp_path, settings)
    LegalIndex.build(
        settings, embedder=HashingEmbedder(settings.hashing_dim), progress=False
    )
    settings.rate_limit_per_minute = 1
    app = create_app(settings)
    now = [1000.0]
    app.state.rate_limiter._clock = lambda: now[0]
    client = TestClient(app)

    assert client.post("/ask", json={"question": QUESTION}).status_code == 200
    assert client.post("/ask", json={"question": QUESTION}).status_code == 429

    now[0] += 60.1  # không sleep thật
    assert client.post("/ask", json={"question": QUESTION}).status_code == 200


class _FlakyLLM:
    """LLM giả: lần đầu lỗi tạm thời, các lần sau thành công."""

    name = "fake"

    def __init__(self) -> None:
        self.calls = 0

    def chat(self, system: str, user: str) -> str:
        self.calls += 1
        if self.calls == 1:
            raise LLMError("429 tạm thời")
        return "Người lao động được nghỉ 06 tháng [1]."


def test_khong_cache_fallback_va_phuc_hoi_llm(tmp_path):
    """Fallback không được cache; LLM phục hồi phải được gọi lại (R-01)."""
    settings = _settings(tmp_path)
    _ingest_mini_corpus(tmp_path, settings)
    index = LegalIndex.build(
        settings, embedder=HashingEmbedder(settings.hashing_dim), progress=False
    )
    app = create_app(settings)
    state = app.state.legal
    state._index = index
    answerer = RAGAnswerer(settings, index=index)
    flaky = _FlakyLLM()
    answerer.llm = flaky
    state._answerer = answerer
    client = TestClient(app)

    first = client.post("/ask", json={"question": QUESTION}).json()
    assert first["llm_fallback"] is True
    assert first["cached"] is False
    assert flaky.calls == 1

    # Cùng key: phải gọi lại LLM thay vì trả fallback đã (không) cache.
    second = client.post("/ask", json={"question": QUESTION}).json()
    assert flaky.calls == 2
    assert second["llm_fallback"] is False
    assert second["mode"].startswith("llm:")
    assert second["cached"] is False

    third = client.post("/ask", json={"question": QUESTION}).json()
    assert flaky.calls == 2
    assert third["cached"] is True
    assert third["mode"].startswith("llm:")
    assert client.get("/health").json()["cache"]["size"] == 1

