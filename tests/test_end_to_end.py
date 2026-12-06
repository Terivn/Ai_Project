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
from legal_rag.generate.llm import LLMError, OpenAICompatibleClient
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

THU_NGHIEM = """LUẬT THỬ NGHIỆM 2024

Chương I. QUY ĐỊNH CHUNG

Điều 1. Quy định thử nghiệm

1. Cơ quan nhà nước có thẩm quyền thực hiện việc quản lý hoạt động thử nghiệm theo quy định của pháp luật hiện hành và bảo đảm công khai, minh bạch, khách quan trong quá trình thực hiện nhiệm vụ được giao.
2. Tổ chức, cá nhân tham gia hoạt động thử nghiệm phải đáp ứng đầy đủ điều kiện về năng lực chuyên môn, cơ sở vật chất, trang thiết bị và nhân sự theo quy định của cơ quan quản lý nhà nước có thẩm quyền.
3. Hồ sơ đề nghị tham gia hoạt động thử nghiệm bao gồm văn bản đề nghị, bản thuyết minh năng lực, danh sách nhân sự chủ chốt và các tài liệu khác có liên quan theo hướng dẫn của cơ quan quản lý.
4. Thời hạn giải quyết hồ sơ là ba mươi ngày làm việc kể từ ngày nhận được hồ sơ hợp lệ; trường hợp cần thiết có thể kéo dài nhưng không quá bốn mươi lăm ngày làm việc.
5. Kinh phí thực hiện hoạt động thử nghiệm được bảo đảm từ nguồn ngân sách nhà nước, nguồn thu hợp pháp của tổ chức tham gia và các nguồn tài trợ hợp pháp khác theo quy định.
6. Nội dung cuối cùng của Điều là MARKER-CUOI; mọi khoản trước đó chỉ là ngữ cảnh và không chứa thông tin cần tìm trong bài kiểm thử này.

Điều 2. Hiệu lực thi hành

1. Luật này có hiệu lực thi hành từ ngày ký ban hành.
"""

CONG_VAN = """CÔNG VĂN HƯỚNG DẪN THỬ NGHIỆM

Đoạn thứ nhất hướng dẫn thủ tục nộp hồ sơ và các giấy tờ cần thiết cho hoạt động thử nghiệm tại địa phương.

Đoạn thứ hai hướng dẫn thời hạn xử lý hồ sơ và trách nhiệm của cơ quan tiếp nhận trong quá trình giải quyết công việc.

Đoạn thứ ba hướng dẫn chế độ báo cáo định kỳ và việc lưu trữ tài liệu phục vụ công tác kiểm tra, giám sát.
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


def _build_long_article(tmp_path):
    settings = _settings(tmp_path)
    settings.article_ranking = True
    settings.expand_parent = True
    # Chunk nhỏ để fixture chắc chắn có nhiều hơn top_k chunk trong một Điều.
    settings.chunk_max_chars = 400
    settings.raw_dir.mkdir(parents=True, exist_ok=True)
    (settings.raw_dir / "thu-nghiem.txt").write_text(THU_NGHIEM, encoding="utf-8")
    ingest([settings.raw_dir], settings)
    index = LegalIndex.build(
        settings, embedder=HashingEmbedder(settings.hashing_dim), progress=False
    )
    return settings, index


def test_direct_lookup_tra_toan_bo_dieu_dai_co_parent(tmp_path):
    """Điều dài có parent: direct lookup trả parent chứa cả khoản cuối."""
    _, index = _build_long_article(tmp_path)
    article_chunks = [c for c in index.chunks if c.article_no == "1"]
    assert len(article_chunks) >= 3  # fixture thực sự bị chia nhiều chunk
    assert index.parents

    result = index.search("Theo Luật Thử Nghiệm, Điều 1 quy định gì?", top_k=2)
    assert result.trace.direct_hit
    merged = "\n".join(
        (c.chunk.raw_text or c.chunk.text) for c in result.chunks
    )
    assert "MARKER-CUOI" in merged


def test_direct_lookup_du_khoan_cuoi_khi_khong_co_parent_va_top_k_nho(tmp_path):
    """Không parent + top_k nhỏ vẫn giữ mọi chunk và answerer dùng khoản cuối."""
    settings, index = _build_long_article(tmp_path)
    index.parents = {}  # mô phỏng chỉ mục cũ không có parent
    question = "Theo Luật Thử Nghiệm, Điều 1 quy định gì?"

    result = index.search(question, top_k=2)
    assert result.trace.direct_hit
    assert len(result.chunks) > 2  # top_k=2 không được cắt chunk của cùng Điều
    assert any(
        "MARKER-CUOI" in (c.chunk.raw_text or c.chunk.text)
        for c in result.chunks
    )

    answer = RAGAnswerer(settings, index=index).ask(question, top_k=2)
    assert "MARKER-CUOI" in answer.answer
    assert answer.citations and answer.citations[0].article_no == "1"


def test_direct_citation_tro_dung_chunk_chua_bang_chung(tmp_path):
    """Câu hỏi có số Điều: citation lấy từ chunk thực sự chứa câu trả lời."""
    settings, index = _build_long_article(tmp_path)
    index.parents = {}  # buộc direct lookup trả nhiều chunk không parent
    question = (
        "Theo Luật Thử Nghiệm, Điều 1 quy định kinh phí hoạt động thử nghiệm "
        "được bảo đảm từ nguồn nào?"
    )

    answer = RAGAnswerer(settings, index=index).ask(question, top_k=2)

    # Test phải thực sự đi qua nhánh direct lookup, không phải retrieval thường.
    assert answer.retrieval.direct_hit
    assert answer.mode == "article-lookup"
    assert index.parents == {}
    assert "ngân sách nhà nước" in answer.answer.lower()
    assert answer.citations

    evidence = next(c for c in answer.citations if "ngân sách" in c.quote.lower())
    source = index.chunk_by_id[evidence.chunk_id]
    assert "ngân sách" in (source.raw_text or source.text).lower()
    first_chunk_id = sorted(
        (c for c in index.chunks if c.article_no == "1"), key=lambda c: c.order
    )[0].chunk_id
    # Bằng chứng nằm ở khoản 5, không phải chunk đầu của Điều.
    assert evidence.chunk_id != first_chunk_id


def test_soft_filter_khong_retry_khi_chi_co_doc_type(tmp_path):
    """Chỉ lọc doc_type (không có doc_hint) thì không retry vô ích."""
    settings = _settings(tmp_path)
    settings.allow_soft_filter = True
    _ingest_mini_corpus(tmp_path, settings)
    index = LegalIndex.build(
        settings, embedder=HashingEmbedder(settings.hashing_dim), progress=False
    )

    result = index.search("nghỉ thai sản", top_k=5, doc_type="Nghị định")

    assert not result.chunks
    assert result.trace.soft_filtered is False


def test_fallback_chunk_khong_bi_gom_thanh_dieu_rong(tmp_path):
    """Chunk công văn (article_no rỗng) không nhận bonus article-level."""
    settings = _settings(tmp_path)
    settings.article_ranking = True
    # Chunk nhỏ để fixture thực sự tách thành nhiều segment cùng doc_id.
    settings.chunk_max_chars = 150
    settings.raw_dir.mkdir(parents=True, exist_ok=True)
    (settings.raw_dir / "cong-van.txt").write_text(CONG_VAN, encoding="utf-8")
    ingest([settings.raw_dir], settings)
    index = LegalIndex.build(
        settings, embedder=HashingEmbedder(settings.hashing_dim), progress=False
    )
    assert all(not c.article_no for c in index.chunks)
    assert len({c.doc_id for c in index.chunks}) == 1
    assert len(index.chunks) >= 2

    result = index.search("thời hạn xử lý hồ sơ thử nghiệm", top_k=5)
    assert result.chunks
    # Mỗi fallback chunk là một nhóm độc lập: article_score = score, không +10%.
    for item in result.chunks:
        assert item.components["article_score"] == item.score


def test_focus_dung_article_score_khi_nguoc_chunk_score(make_chunk, make_scored):
    """Điều đứng đầu theo article_score không bị focus xếp lại bằng chunk score."""
    a1 = make_scored(
        make_chunk(chunk_id="a::c0", article_no="A", parent_id="a::full"),
        score=0.60,
        article_score=0.88,
    )
    a2 = make_scored(
        make_chunk(chunk_id="a::c1", article_no="A", parent_id="a::full"),
        score=0.60,
        article_score=0.88,
    )
    b1 = make_scored(
        make_chunk(chunk_id="b::c0", article_no="B", parent_id="b::full"),
        score=0.70,
        article_score=0.77,
    )

    focus = RAGAnswerer._focus_chunks(None, [a1, a2, b1])

    assert focus
    assert focus[0].chunk.article_no == "A"
    assert [c.chunk.chunk_id for c in focus[:2]] == ["a::c0", "a::c1"]


def test_focus_giu_article_score_khi_tron_dieu_va_fallback(make_chunk, make_scored):
    """Danh sách hỗn hợp 1 Điều + fallback: không xếp lại bằng chunk score."""
    a = make_scored(
        make_chunk(chunk_id="a::c0", article_no="A", parent_id="a::full"),
        score=0.60,
        article_score=0.88,
    )
    b = make_scored(
        make_chunk(
            chunk_id="b::c0",
            doc_id="demo-b",
            article_no="",
            parent_id="",
        ),
        score=0.90,
        article_score=0.85,
    )

    focus = RAGAnswerer._focus_chunks(None, [a, b])

    assert focus
    # article_score của A (0.88) > B (0.85) dù chunk score A (0.60) < B (0.90).
    assert focus[0].chunk.chunk_id == "a::c0"

    # Khi article ranking tắt, không có article_score ⇒ giữ hành vi cũ theo
    # chunk score (B đứng trước).
    a.components.pop("article_score", None)
    b.components.pop("article_score", None)
    focus_off = RAGAnswerer._focus_chunks(None, [a, b])
    assert focus_off[0].chunk.chunk_id == "b::c0"


def test_merge_article_text_khu_overlap_khoan_ngan(make_chunk, make_scored):
    """Overlap ngắn hơn 20 ký tự vẫn được khử theo ranh giới dòng/khoản."""
    c0 = make_scored(
        make_chunk(
            chunk_id="a::c0",
            order=0,
            raw_text="1. Nội dung khoản thứ nhất đủ dài.\n2. Đất ở.",
        ),
        score=1.0,
    )
    c1 = make_scored(
        make_chunk(
            chunk_id="a::c1",
            order=1,
            raw_text="2. Đất ở.\n3. Nội dung khoản thứ ba đủ dài.",
        ),
        score=1.0,
    )

    merged = RAGAnswerer._merge_article_text([c1, c0])

    assert merged.count("2. Đất ở.") == 1
    assert "1. Nội dung khoản thứ nhất" in merged
    assert "3. Nội dung khoản thứ ba" in merged


def test_direct_summary_citation_quote_thuoc_dung_chunk(tmp_path):
    """Tóm tắt Điều nhiều chunk: mỗi quote phải thuộc chunk được cite."""
    settings, index = _build_long_article(tmp_path)
    index.parents = {}
    question = "Theo Luật Thử Nghiệm, Điều 1 quy định gì?"

    answer = RAGAnswerer(settings, index=index).ask(question, top_k=2)

    assert answer.retrieval.direct_hit
    assert answer.mode == "article-lookup"
    assert len(answer.citations) >= 2
    for citation in answer.citations:
        source = index.chunk_by_id[citation.chunk_id]
        raw = (source.raw_text or source.text).strip()
        assert citation.quote
        assert citation.quote in raw


def test_expand_parent_khong_mat_child_khi_thieu_parent(tmp_path):
    """expand_parent=True + parent map rỗng: giữ từng child theo chunk_id."""
    settings, index = _build_long_article(tmp_path)
    index.parents = {}
    article_chunks = [c for c in index.chunks if c.article_no == "1"]
    assert len(article_chunks) >= 3

    result = index.search(
        "nội dung quy định về hồ sơ và kinh phí hoạt động thử nghiệm",
        top_k=10,
    )

    kept = [c for c in result.chunks if c.chunk.article_no == "1"]
    assert len(kept) >= 2
    assert len({c.chunk.chunk_id for c in kept}) == len(kept)


def test_expand_parent_co_parent_chi_tra_mot_dieu(tmp_path):
    """Có parent thật: nhiều child cùng Điều được gộp thành một parent."""
    settings, index = _build_long_article(tmp_path)
    assert index.parents

    result = index.search(
        "nội dung quy định về hồ sơ và kinh phí hoạt động thử nghiệm",
        top_k=10,
    )

    article_one = [c for c in result.chunks if c.chunk.article_no == "1"]
    assert len(article_one) == 1
    assert article_one[0].components.get("expanded") == 1.0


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
    """Timeout được thử lại max_retries lần (backoff ngắn) rồi mới raise LLMError.

    Chính sách từ #4: backoff = retry_backoff * lần thử (0,5 s; 1,0 s), không
    còn 1,5 s / 3,0 s; lỗi 4xx cấu hình không thử lại (tests/test_llm_failfast.py).
    """
    slept: list[float] = []
    monkeypatch.setattr("legal_rag.generate.llm.time.sleep", slept.append)

    transport = _TimeoutRequests()
    client = OpenAICompatibleClient(
        base_url="http://example.invalid/v1",
        model="fake",
        api_key="test-key",
        timeout=5,
        max_retries=2,
        total_budget=100,
    )
    client._requests = transport

    with pytest.raises(LLMError):
        client.chat("system", "user")

    assert transport.calls == 3
    assert transport.timeouts == [5, 5, 5]
    assert slept == [0.5, 1.0]


def test_api_returns_fallback_after_llm_retries_fail(tmp_path, monkeypatch):
    """/ask dùng client thật: timeout 3 lần → extractive + warning fallback.

    Từ #4, endpoint cloud thiếu key bị chặn trước khi gửi request (xem
    test_api_cloud_llm_without_key_falls_back_without_request), nên client ở
    đây phải có key để đi đúng chuỗi timeout → thử lại; backoff 0,5 s / 1,0 s.
    """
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
        api_key="test-key",
        timeout=5,
        max_retries=2,
        total_budget=100,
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
    assert slept == [0.5, 1.0]
    assert body["mode"] == "extractive"
    assert body["llm_fallback"] is True
    assert body["citations"]
    assert any("LLM không khả dụng" in w for w in body["warnings"])


def test_api_cloud_llm_without_key_falls_back_without_request(tmp_path, monkeypatch):
    """/ask với client trỏ endpoint cloud mà thiếu key: không gửi request nào,
    không sleep, vẫn trả 200 + extractive + fallback (#4). Cấu hình app giống
    test trên; chỉ client không có key."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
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

    assert response.status_code == 200
    assert transport.calls == 0
    assert slept == []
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
    detail = response.json()["detail"]
    assert "build-index" in detail
    assert "khôi phục artifact từ Git" in detail
    assert "README" in detail
    assert "index riêng" in detail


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


@pytest.mark.parametrize("payload", ["[1]", "123", '"scalar"', "null"])
def test_health_manifest_sai_kieu_tra_degraded(tmp_path, payload):
    """Manifest JSON hợp lệ cú pháp nhưng array/scalar phải là degraded, không 500."""
    settings = _settings(tmp_path)
    _ingest_mini_corpus(tmp_path, settings)
    LegalIndex.build(
        settings, embedder=HashingEmbedder(settings.hashing_dim), progress=False
    )
    (settings.index_dir / "manifest.json").write_text(payload, encoding="utf-8")

    body = TestClient(create_app(settings)).get("/health").json()

    assert body["status"] == "degraded"
    assert body["index_ready"] is False
    assert body["index_version"] == ""
    assert body["error"]


def test_health_manifest_thieu_truong_bat_buoc_tra_degraded(tmp_path):
    """Object thiếu trường số bắt buộc không được cấp identity."""
    settings = _settings(tmp_path)
    _ingest_mini_corpus(tmp_path, settings)
    LegalIndex.build(
        settings, embedder=HashingEmbedder(settings.hashing_dim), progress=False
    )
    (settings.index_dir / "manifest.json").write_text(
        '{"n_chunks": 1}', encoding="utf-8"
    )

    body = TestClient(create_app(settings)).get("/health").json()

    assert body["status"] == "degraded"
    assert body["index_ready"] is False
    assert body["index_version"] == ""
    assert body["error"]


def test_health_giu_identity_khi_manifest_doi_ten_sau_load(tmp_path):
    """Manifest bị di chuyển sau khi load: health vẫn phản ánh index trong RAM."""
    settings = _settings(tmp_path)
    _ingest_mini_corpus(tmp_path, settings)
    LegalIndex.build(
        settings, embedder=HashingEmbedder(settings.hashing_dim), progress=False
    )

    app = create_app(settings)
    client = TestClient(app)

    first = client.get("/health").json()
    assert first["status"] == "ok"
    assert first["index_ready"] is True
    version = first["index_version"]
    assert version
    n_chunks = first["index_manifest"]["n_chunks"]
    assert n_chunks == first["chunks"]

    manifest = settings.index_dir / "manifest.json"
    manifest.rename(settings.index_dir / "manifest.json.bak")

    second = client.get("/health").json()
    assert second["status"] == "ok"
    assert second["index_ready"] is True
    assert second["index_version"] == version
    assert second["index_manifest"]["n_chunks"] == n_chunks

    asked = client.post("/ask?offline=1", json={"question": QUESTION})
    assert asked.status_code == 200
    assert asked.json()["citations"]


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
