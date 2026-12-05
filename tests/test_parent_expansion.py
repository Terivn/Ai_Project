"""Regression coverage for full parent storage and bounded prompt selection."""

from __future__ import annotations

import re

from legal_rag.config import default_settings
from legal_rag.generate.prompts import build_context
from legal_rag.index.bm25 import BM25
from legal_rag.index.embedder import HashingEmbedder
from legal_rag.index.retriever import LegalIndex
from legal_rag.types import LegalDocument, ScoredChunk
from legal_rag.ingest.chunker import chunk_document


class _Counter:
    runtime_limit = 128

    def content_offsets(self, text: str) -> list[tuple[int, int]]:
        return [match.span() for match in re.finditer(r"\S+", text)]

    def count(self, text: str) -> int:
        return len(self.content_offsets(text)) + 2


def _long_document() -> LegalDocument:
    long_body = "1. " + ("quy định bảo toàn nội dung pháp lý. " * 260) + "MỐC_KẾT_THÚC."
    return LegalDocument(
        doc_id="long-law",
        title="Luật Parent Đầy Đủ",
        text=(
            "Điều 1. Điều dài\n" + long_body + "\n"
            "Điều 2. Điều khác\nNội dung ngắn để parser nhận diện cấu trúc."
        ),
    )


def test_expand_parent_returns_complete_article_beyond_6000_chars(tmp_path):
    """Retrieval expansion must return stored full parent, not a context-truncated copy."""
    document = _long_document()
    counter = _Counter()
    chunked = chunk_document(
        document, token_counter=counter, token_budget=120, overlap_tokens=16, min_chars=1
    )
    parent = chunked.parents["long-law::a1::full"]
    assert len(parent.raw_text) > 6000
    assert parent.token_count == counter.count(parent.text)

    index = LegalIndex(
        chunks=chunked.chunks,
        docs=[document],
        parents=chunked.parents,
        bm25=BM25.from_texts([chunk.text for chunk in chunked.chunks]),
        dense=None,
        embedder=HashingEmbedder(),
        settings=default_settings(root_dir=tmp_path, data_dir=tmp_path / "data"),
    )
    found = index.search("bảo toàn nội dung pháp lý", method="bm25", expand_parent=True, top_k=1)
    assert found.chunks[0].chunk.chunk_id == parent.chunk_id
    assert found.chunks[0].chunk.text.endswith("MỐC_KẾT_THÚC.")


def test_context_token_limit_excludes_oversized_first_parent_without_mutation():
    """The first parent cannot bypass ``max_context_tokens``; storage remains intact."""
    parent = chunk_document(
        _long_document(), token_counter=_Counter(), token_budget=120, min_chars=1
    ).parents["long-law::a1::full"]
    small = parent.from_dict({
        "chunk_id": "small", "doc_id": "small", "text": "nguồn ngắn hợp lệ", "raw_text": "nguồn ngắn hợp lệ"
    })
    context, used = build_context(
        [ScoredChunk(parent, 1.0), ScoredChunk(small, 0.5)],
        max_chars=100_000,
        max_tokens=12,
        token_count=_Counter().count,
    )
    assert parent.text.endswith("MỐC_KẾT_THÚC.")
    assert [item.chunk.chunk_id for item in used] == ["small"]
    assert _Counter().count(context) <= 12
