"""Kiểm thử chunking theo cấu trúc Điều/Khoản và small-to-big."""

from __future__ import annotations

from math import ceil
import os
from pathlib import Path

from legal_rag.ingest.chunker import chunk_document, chunk_documents
from legal_rag.types import LegalDocument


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


def _baseline_token_count(text: str) -> tuple[int, str]:
    """Đếm token offline; chỉ dùng proxy khi tokenizer baseline không có trong cache."""
    model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    cache_root = Path(
        os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub")
    )
    model_cache = cache_root / "models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2"
    if not model_cache.is_dir():
        # Proxy được ghi rõ để test không tải model qua mạng; không phải số token thật.
        return ceil(len(text) / 4), "proxy 4 ký tự/token (tokenizer baseline không có local)"
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    except (ImportError, OSError):
        # Proxy được ghi rõ để test không tải model qua mạng; không phải số token thật.
        return ceil(len(text) / 4), "proxy 4 ký tự/token (tokenizer baseline không có local)"
    token_ids = tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"]
    return len(token_ids), f"tokenizer local {tokenizer.name_or_path}"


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
    doc = _structured_doc("Nội dung ngắn vẫn nằm trong ngân sách body.")
    doc.title = "Luật thử nghiệm có tên dài để kiểm tra ngân sách header"
    result = chunk_document(doc, max_chars=100, min_chars=20, context_header=True)

    article_chunks = [chunk for chunk in result.chunks if chunk.article_no == "1"]
    assert article_chunks, "fixture phải được parse thành Điều 1, không được fallback"
    assert {chunk.article_no for chunk in result.chunks} == {"1", "2"}
    assert all(
        len(chunk.text) <= 100 for chunk in article_chunks
    ), "context header không được khiến chunk.text vượt max_chars"


def test_long_clause_split_respects_size_limit():
    """Một Khoản dài phải tạo mảnh không rỗng và không vượt ngân sách cuối cùng."""
    long_clause = "1. " + ("quyền và nghĩa vụ được quy định rõ ràng " * 16) + "."
    result = chunk_document(
        _structured_doc(long_clause),
        max_chars=180,
        min_chars=20,
        overlap_clauses=0,
        context_header=True,
    )

    article_chunks = [chunk for chunk in result.chunks if chunk.article_no == "1"]
    assert len(article_chunks) > 1, "fixture phải kích hoạt tách Khoản dài"
    assert all(chunk.text.strip() for chunk in article_chunks), "tách Khoản không được tạo chunk rỗng"
    assert all(
        len(chunk.text) <= 180 * 1.1 for chunk in article_chunks
    ), "chunk sau khi thêm header phải không vượt max_chars * 1.1"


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
    )

    article_chunks = [chunk for chunk in result.chunks if chunk.article_no == "1"]
    assert len(article_chunks) >= 2, "fixture phải tạo nhiều nhóm Khoản để overlap"
    assert all(
        len(chunk.text) <= 900 for chunk in article_chunks
    ), "overlap không được tạo chunk lớn hơn ngân sách 900 ký tự"


def test_chunk_respects_embedder_token_limit():
    """Chunk dưới 900 ký tự vẫn phải vừa giới hạn 128 token của embedder baseline."""
    vietnamese_body = "1. " + ("quyền lợi hợp pháp của người lao động " * 18)
    result = chunk_document(
        _structured_doc(vietnamese_body),
        max_chars=900,
        min_chars=20,
        overlap_clauses=0,
        context_header=False,
    )

    article_chunks = [chunk for chunk in result.chunks if chunk.article_no == "1"]
    assert len(article_chunks) == 1, "fixture phải giữ dưới giới hạn ký tự hiện hành"
    token_count, counting_mode = _baseline_token_count(article_chunks[0].text)
    assert token_count <= 128, (
        f"chunk vượt giới hạn embedder 128 token ({token_count}; {counting_mode})"
    )
