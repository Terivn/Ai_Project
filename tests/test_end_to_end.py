"""Kiểm thử tích hợp: ingest → build-index → hỏi đáp → API.

Dùng ``HashingEmbedder`` thay cho mô hình neural để test nhanh, không cần tải
mạng. Đây cũng chính là chế độ fallback của hệ thống trong CI.
"""

import threading

from fastapi.testclient import TestClient

from legal_rag.api.app import create_app
from legal_rag.config import default_settings
from legal_rag.generate.answerer import RAGAnswerer
from legal_rag.index import HashingEmbedder, LegalIndex
from legal_rag.ingest.pipeline import ingest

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


def test_article_ranking_enriches_retrieval(tmp_path):
    """Article-level ranking giúp Điều đúng xuất hiện sớm hơn."""
    settings = _settings(tmp_path)
    settings.article_ranking = True
    _ingest_mini_corpus(tmp_path, settings)
    index = LegalIndex.build(
        settings, embedder=HashingEmbedder(settings.hashing_dim), progress=False
    )
    answerer = RAGAnswerer(settings, index=index)
    answer = answerer.ask(QUESTION)
    assert answer.evidence_sufficient
    assert "06 tháng" in answer.answer
    assert answer.retrieval.article_ranking is True


def test_article_lookup_returns_full_article(tmp_path):
    """lookup_article trả toàn bộ parent, không chỉ chunk đầu."""
    settings = _settings(tmp_path)
    settings.article_ranking = True
    _ingest_mini_corpus(tmp_path, settings)
    index = LegalIndex.build(
        settings, embedder=HashingEmbedder(settings.hashing_dim), progress=False
    )
    doc_id = next(d.doc_id for d in index.docs if "Lao" in d.title)
    doc = index.lookup_article(doc_id, "1")
    assert len(doc) >= 1
    chunk = doc[0].chunk
    assert "06 tháng" in (chunk.raw_text or chunk.text)
    assert "Điều 1" in (chunk.raw_text or chunk.text)


def test_soft_filter_does_not_infinite_loop(tmp_path):
    """Soft filter không đệ quy vô hạn."""
    settings = _settings(tmp_path)
    settings.allow_soft_filter = True
    _ingest_mini_corpus(tmp_path, settings)
    index = LegalIndex.build(
        settings, embedder=HashingEmbedder(settings.hashing_dim), progress=False
    )
    answerer = RAGAnswerer(settings, index=index)
    answer = answerer.ask("Nghỉ thai sản bao lâu?", doc_ids=[])
    assert answer is not None


def test_soft_filter_really_relaxes_doc_hint(tmp_path):
    """Retry soft-filter phải bỏ doc_hint, không lặp lại đúng bộ lọc cũ."""
    settings = _settings(tmp_path)
    settings.allow_soft_filter = True
    settings.article_ranking = False
    _ingest_mini_corpus(tmp_path, settings)
    index = LegalIndex.build(
        settings, embedder=HashingEmbedder(settings.hashing_dim), progress=False
    )
    dat_dai_id = next(d.doc_id for d in index.docs if "Đất" in d.title)
    lao_dong_id = next(d.doc_id for d in index.docs if "Lao" in d.title)

    result = index.search(
        "Luật Đất đai quy định về nghỉ thai sản bao lâu?", top_k=5
    )

    assert result.trace.soft_filtered is True
    assert dat_dai_id not in result.trace.filters["doc_ids"]
    assert any(c.chunk.doc_id == lao_dong_id for c in result.chunks)

