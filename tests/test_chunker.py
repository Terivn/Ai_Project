"""Kiểm thử chunking theo cấu trúc Điều/Khoản và small-to-big."""

from __future__ import annotations

import re

import pytest

from legal_rag.ingest.chunker import ChunkingError, chunk_document, chunk_documents
from legal_rag.types import LegalDocument


TOKEN_BUDGET = 120


def _doc(text: str, doc_id: str = "demo") -> LegalDocument:
    return LegalDocument(
        doc_id=doc_id,
        title="Luật Thử Nghiệm",
        doc_number="01/2024/QH15",
        doc_type="Luật",
        source_url="https://example.test/luat",
        text=text,
    )


def _structured_doc(article_one_body: str, article_two_body: str = "Nội dung Điều hai.") -> LegalDocument:
    """Tạo hai Điều để parser chọn đường structured thay vì fallback."""
    return _doc(
        "Chương I. QUY ĐỊNH CHUNG\n"
        "Điều 1. Phạm vi điều chỉnh\n"
        f"{article_one_body}\n"
        "Điều 2. Điều khoản thi hành\n"
        f"{article_two_body}"
    )


class _DeterministicTokenCounter:
    """Unit-test double; exact MiniLM verification belongs to the audit command."""

    runtime_limit = 128

    def count(self, text: str) -> int:
        return len(self.content_offsets(text)) + 2  # CLS/SEP-like special tokens

    def content_offsets(self, text: str) -> list[tuple[int, int]]:
        return [match.span() for match in re.finditer(r"\S+", text)]


def _minilm_counter():
    return _DeterministicTokenCounter()


def _token_kwargs() -> dict:
    counter = _minilm_counter()
    return {"token_counter": counter, "token_budget": TOKEN_BUDGET, "overlap_tokens": 16}


def test_short_article_becomes_single_chunk_with_context_header():
    doc = _doc(
        "Chương I. QUY ĐỊNH CHUNG\n"
        "Điều 1. Phạm vi điều chỉnh\n"
        "Luật này quy định về thử nghiệm hệ thống hỏi đáp pháp luật.\n"
        "Điều 2. Đối tượng áp dụng\n"
        "Tổ chức, cá nhân có liên quan."
    )
    result = chunk_document(doc)
    assert len(result.chunks) == 2
    chunk = next(c for c in result.chunks if c.article_no == "1")
    assert chunk.chunk_id == "demo::a1::c0"
    assert chunk.article_no == "1"
    assert chunk.parent_id == "demo::a1::full"
    assert chunk.text.startswith(
        "Luật Thử Nghiệm | Chương I. QUY ĐỊNH CHUNG | Điều 1. Phạm vi điều chỉnh"
    )
    assert "thử nghiệm hệ thống" in chunk.raw_text
    assert result.parents == {}


def test_long_article_is_split_and_parent_is_kept():
    clause = "Nội dung quy định chi tiết " + ("về quyền và nghĩa vụ của các bên " * 8) + "."
    body = "\n".join(f"{i}. {clause}" for i in range(1, 7))
    doc = _doc(
        "Chương II. QUYỀN VÀ NGHĨA VỤ\n"
        "Điều 1. Quy định chi tiết\n" + body + "\n"
        "Điều 2. Điều khoản chuyển tiếp\n"
        "Quy định cũ được áp dụng trong thời gian chuyển tiếp."
    )
    result = chunk_document(doc, max_chars=700, min_chars=80, overlap_clauses=1)
    long_chunks = [c for c in result.chunks if c.article_no == "1"]
    parent_id = "demo::a1::full"
    assert len(long_chunks) > 1
    assert parent_id in result.parents
    assert all(c.parent_id == parent_id for c in long_chunks)
    assert all(len(c.text) <= 900 for c in result.chunks)
    assert any("Khoản" in c.text for c in long_chunks)
    assert result.parents[parent_id].article_no == "1"


def test_document_without_article_structure_falls_back_to_segments():
    doc = _doc(
        "Thông báo số 12/TB-UBND\n\n"
        "Về việc triển khai thủ tục hành chính mới.\n\n"
        "Các cơ quan, đơn vị nghiêm túc thực hiện nội dung sau đây."
    )
    result = chunk_document(doc)
    assert result.chunks
    assert all("::seg" in c.chunk_id for c in result.chunks)
    assert result.parents == {}


def test_chunk_documents_aggregates_stats():
    docs = [
        _doc("Điều 1. A\nNội dung A.", doc_id="d1"),
        _doc("Điều 1. B\nNội dung B.", doc_id="d2"),
    ]
    result = chunk_documents(docs)
    assert result.stats["total_chunks"] == 2
    assert result.stats["d1"] == 1
    assert result.stats["d2"] == 1


def test_context_header_respects_max_chars():
    """Header ngữ cảnh phải nằm trong ngân sách chunk, kể cả khi body ngắn."""
    max_chars = 900
    body = "Nội dung có ích cho việc truy hồi. " * 17
    doc = _structured_doc(body)
    doc.title = "Luật thử nghiệm " + ("về quy định áp dụng " * 18)
    header = (
        f"{doc.title} | Chương I. QUY ĐỊNH CHUNG | "
        "Điều 1. Phạm vi điều chỉnh"
    )
    assert len(header) < max_chars, "fixture cần header tự nó nằm trong ngân sách"
    assert len(body) < max_chars, "fixture cần body tự nó nằm trong ngân sách"
    assert len(header) + 1 + len(body) > max_chars, "fixture phải chỉ overflow sau header"
    result = chunk_document(doc, max_chars=max_chars, min_chars=20, context_header=True, **_token_kwargs())

    article_chunks = [chunk for chunk in result.chunks if chunk.article_no == "1"]
    assert article_chunks, "fixture phải được parse thành Điều 1, không được fallback"
    assert {chunk.article_no for chunk in result.chunks} == {"1", "2"}
    assert all(
        _minilm_counter().count(chunk.text) <= TOKEN_BUDGET for chunk in result.chunks
    ), "context header không được khiến chunk vượt token budget"


def test_long_clause_split_respects_size_limit():
    """Một Khoản dài phải tạo mảnh không rỗng và không vượt ngân sách cuối cùng."""
    long_clause = "1. " + ("quyền và nghĩa vụ được quy định rõ ràng " * 16) + "."
    result = chunk_document(
        _structured_doc(long_clause),
        max_chars=180,
        min_chars=20,
        overlap_clauses=0,
        context_header=True,
        **_token_kwargs(),
    )

    article_chunks = [chunk for chunk in result.chunks if chunk.article_no == "1"]
    assert len(article_chunks) > 1, "fixture phải kích hoạt tách Khoản dài"
    assert all(chunk.text.strip() for chunk in article_chunks), "tách Khoản không được tạo chunk rỗng"
    assert all(
        _minilm_counter().count(chunk.text) <= TOKEN_BUDGET for chunk in article_chunks
    ), "chunk sau khi thêm header phải không vượt token budget"


def test_clause_overlap_respects_size_limit():
    """Overlap Khoản không được giữ nguyên Khoản trước rồi ghép vượt ngân sách."""
    first_clause = "1. " + ("a " * 430)
    second_clause = "2. " + ("b " * 430)
    result = chunk_document(
        _structured_doc(f"{first_clause}\n{second_clause}"),
        max_chars=900,
        min_chars=20,
        overlap_clauses=1,
        context_header=False,
        **_token_kwargs(),
    )

    article_chunks = [chunk for chunk in result.chunks if chunk.article_no == "1"]
    assert len(article_chunks) >= 2, "fixture phải tạo nhiều nhóm Khoản để overlap"
    assert all(
        _minilm_counter().count(chunk.text) <= TOKEN_BUDGET for chunk in article_chunks
    ), "overlap không được tạo chunk lớn hơn token budget"


def test_chunk_respects_embedder_token_budget():
    """MiniLM tokenizer thật phải giới hạn từng retrieval chunk, không dùng proxy ký tự."""
    vietnamese_body = "1. " + ("quyền lợi hợp pháp của người lao động " * 18)
    result = chunk_document(
        _structured_doc(vietnamese_body),
        max_chars=900,
        min_chars=20,
        overlap_clauses=0,
        context_header=False,
        **_token_kwargs(),
    )

    article_chunks = [chunk for chunk in result.chunks if chunk.article_no == "1"]
    assert article_chunks, "fixture phải tạo retrieval chunk, không được làm rỗng nội dung"
    assert len(vietnamese_body) <= 900, "fixture phải nằm trong ngân sách ký tự lịch sử"
    assert _minilm_counter().count(vietnamese_body) > TOKEN_BUDGET
    for chunk in article_chunks:
        token_count = _minilm_counter().count(chunk.text)
        assert token_count <= TOKEN_BUDGET, (
            f"chunk {chunk.chunk_id} vượt MiniLM budget: {token_count} > {TOKEN_BUDGET}"
        )


def test_token_chunker_preserves_full_parent_for_long_article():
    """Parent là bản Điều đầy đủ; ngân sách prompt không được cắt dữ liệu lưu trữ."""
    tail = "NỘI DUNG CUỐI ĐIỀU PHẢI CÒN NGUYÊN."
    body = "1. " + ("quy định áp dụng cho người lao động. " * 80) + tail
    result = chunk_document(_structured_doc(body), min_chars=20, **_token_kwargs())
    parent = result.parents["demo::a1::full"]
    assert parent.raw_text.endswith(tail)
    assert parent.text.endswith(tail)
    assert len([c for c in result.chunks if c.article_no == "1"]) > 1
    assert any(tail in c.raw_text for c in result.chunks), "mảnh cuối ngắn không được bị loại"


def test_token_chunker_rejects_header_that_exhausts_budget():
    """Không được im lặng làm rơi body khi header một mình đã hết budget."""
    doc = _structured_doc("1. Nội dung pháp lý cần được giữ lại.")
    doc.title = "tiêu đề " * 200
    with pytest.raises(ChunkingError, match="Context header"):
        chunk_document(doc, min_chars=20, **_token_kwargs())


def test_token_chunker_applies_budget_to_fallback_segments():
    """Văn bản không có hai Điều cũng phải được cắt theo tokenizer thật."""
    document = _doc("Nội dung không cấu trúc. " * 180)
    result = chunk_document(document, min_chars=20, **_token_kwargs())
    assert result.chunks
    assert all(_minilm_counter().count(chunk.text) <= TOKEN_BUDGET for chunk in result.chunks)


def test_token_chunker_rejects_budget_above_model_limit():
    """Cấu hình lớn hơn hard limit phải fail trước khi tạo chunk."""
    with pytest.raises(ChunkingError, match="chunk_token_budget"):
        chunk_document(
            _structured_doc("1. Nội dung hợp lệ."),
            min_chars=20,
            token_counter=_minilm_counter(),
            token_budget=_minilm_counter().runtime_limit + 1,
        )


def test_hard_token_split_keeps_source_substrings_without_decode_rewrite():
    """Hard split slices original offsets so punctuation/diacritics are not decoded anew."""
    clause = "1. " + "Điều-kiện, quyền; nghĩa-vụ! " * 24 + "DẤU_MỐC_CUỐI."
    result = chunk_document(
        _structured_doc(clause),
        context_header=False,
        min_chars=1,
        token_counter=_minilm_counter(),
        token_budget=12,
        overlap_tokens=2,
    )
    chunks = [chunk for chunk in result.chunks if chunk.article_no == "1"]
    assert len(chunks) > 1
    assert all(chunk.raw_text in _structured_doc(clause).text for chunk in chunks)
    assert any("DẤU_MỐC_CUỐI." in chunk.raw_text for chunk in chunks)
