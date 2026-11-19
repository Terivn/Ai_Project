"""Kiểm thử chunking theo cấu trúc Điều/Khoản và small-to-big."""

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
