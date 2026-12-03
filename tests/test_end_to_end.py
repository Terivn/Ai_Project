"""Kiểm thử tích hợp: ingest → build-index → hỏi đáp → API.

Dùng ``HashingEmbedder`` thay cho mô hình neural để test nhanh, không cần tải
mạng. Đây cũng chính là chế độ fallback của hệ thống trong CI.
"""

import re
import threading

import pytest
from fastapi.testclient import TestClient

from legal_rag.api.app import create_app
from legal_rag.config import default_settings
from legal_rag.generate.answerer import RAGAnswerer
from legal_rag.index import HashingEmbedder, LegalIndex
from legal_rag.index import retriever as retriever_module
from legal_rag.ingest.pipeline import ingest
from legal_rag.ingest import pipeline as pipeline_module
from legal_rag.ingest.token_counter import TokenizerUnavailableError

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


class _UnitTokenCounter:
    """Keep unit tests independent from the machine's Hugging Face cache."""

    runtime_limit = 128

    def content_offsets(self, text):
        return [match.span() for match in re.finditer(r"\S+", text)]

    def count(self, text):
        return len(self.content_offsets(text)) + 2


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


def test_explicit_hashing_ingest_never_loads_minilm_tokenizer(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    def forbidden(*args, **kwargs):
        raise AssertionError("MiniLM tokenizer was loaded for hashing")
    monkeypatch.setattr(pipeline_module, "load_sentence_transformer_token_counter", forbidden)
    monkeypatch.setattr(retriever_module, "load_sentence_transformer_token_counter", forbidden)
    docs, result, report = _ingest_mini_corpus(tmp_path, settings)
    assert docs and result.chunks and report.chunks
    assert all(chunk.token_count == 0 for chunk in result.chunks)
    index = LegalIndex.build(settings, embedder=HashingEmbedder(settings.hashing_dim), progress=False)
    answer = RAGAnswerer(settings, index=index).ask(QUESTION)
    assert answer.mode == "extractive" and answer.citations


def test_minilm_ingest_requires_real_tokenizer(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    settings.embedder = "st"
    settings.raw_dir.mkdir(parents=True, exist_ok=True)
    (settings.raw_dir / "lao-dong.txt").write_text(LAO_DONG, encoding="utf-8")
    def unavailable(*args, **kwargs):
        raise TokenizerUnavailableError("cache absent")
    monkeypatch.setattr(pipeline_module, "load_sentence_transformer_token_counter", unavailable)
    with pytest.raises(TokenizerUnavailableError, match="cache absent"):
        ingest([settings.raw_dir], settings)
    assert not settings.chunks_path.exists()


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


def test_minilm_candidate_build_refuses_automatic_hashing_fallback(tmp_path, monkeypatch):
    """A blocked MiniLM runtime cannot silently produce a falsely-labelled candidate."""
    settings = _settings(tmp_path)
    settings.embedder = "auto"
    settings.raw_dir.mkdir(parents=True, exist_ok=True)
    (settings.raw_dir / "lao-dong.txt").write_text(LAO_DONG, encoding="utf-8")
    ingest([settings.raw_dir], settings, token_counter=_UnitTokenCounter())
    monkeypatch.setattr(
        retriever_module, "load_sentence_transformer_token_counter", lambda *args, **kwargs: _UnitTokenCounter()
    )
    monkeypatch.setattr(
        retriever_module, "get_embedder", lambda _settings: HashingEmbedder(256)
    )
    with pytest.raises(RuntimeError, match="từ chối fallback hashing"):
        LegalIndex.build(settings, progress=False)
