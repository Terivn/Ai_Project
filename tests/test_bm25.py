"""Kiểm thử BM25 tự cài đặt."""

from legal_rag.index.bm25 import BM25


DOCS = [
    "Lao động nữ được nghỉ thai sản 06 tháng.",
    "Người sử dụng lao động phải trả lương đúng hạn.",
    "Thời hạn góp vốn là 90 ngày kể từ ngày cấp giấy chứng nhận.",
]


def test_bm25_ranks_matching_document_first():
    index = BM25.from_texts(DOCS)
    ranked = index.search("nghỉ thai sản", top_k=3)
    assert ranked
    assert ranked[0][0] == 0
    assert ranked[0][1] > 0


def test_bm25_matches_query_without_diacritics():
    index = BM25.from_texts(DOCS)
    ranked = index.search("thoi han gop von", top_k=1)
    assert ranked and ranked[0][0] == 2


def test_bm25_returns_empty_when_no_term_matches():
    index = BM25.from_texts(DOCS)
    assert index.search("điện thoại thông minh", top_k=3) == []


def test_bm25_allowed_mask_filters_documents():
    import numpy as np

    index = BM25.from_texts(DOCS)
    allowed = np.array([False, False, True])
    ranked = index.search("lao động", top_k=3, allowed=allowed)
    assert all(doc_id == 2 for doc_id, _ in ranked)


def test_bm25_save_and_load_roundtrip(tmp_path):
    index = BM25.from_texts(DOCS)
    index.save(tmp_path)
    loaded = BM25.load(tmp_path)
    assert loaded.n_docs == index.n_docs
    assert loaded.n_tokens == index.n_tokens
    assert loaded.search("thai sản", top_k=1)[0][0] == 0


def test_bm25_handles_empty_index():
    index = BM25.from_texts([])
    assert index.n_docs == 0
    assert index.search("bất kỳ", top_k=3) == []
