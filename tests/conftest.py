"""Cấu hình chung cho pytest và các fixture dựng dữ liệu nhỏ."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from legal_rag.types import Chunk, ScoredChunk  # noqa: E402


@pytest.fixture
def make_chunk():
    """Tạo :class:`Chunk` với các trường mặc định hợp lý."""

    def _make(**overrides) -> Chunk:
        data = {
            "chunk_id": "demo::a1::c0",
            "doc_id": "demo",
            "text": "",
            "raw_text": "",
            "doc_title": "Luật Demo",
            "doc_number": "01/2024/QH15",
            "doc_type": "Luật",
            "chapter": "Chương I",
            "article_no": "1",
            "article_title": "Phạm vi điều chỉnh",
            "parent_id": "demo::a1::full",
            "source_url": "https://example.test/demo",
        }
        data.update(overrides)
        if not data["text"]:
            data["text"] = data["raw_text"] or "Nội dung demo."
        if not data["raw_text"]:
            data["raw_text"] = data["text"]
        return Chunk(**data)

    return _make


@pytest.fixture
def make_scored(make_chunk):
    """Tạo :class:`ScoredChunk` kèm component phục vụ rerank/confidence."""

    def _make(chunk: Chunk | None = None, *, score: float = 1.0, **components):
        chunk = chunk or make_chunk()
        base = {"coverage": 0.8, "bm25": 8.0, "phrase": 0.5, "title": 0.4}
        base.update(components)
        return ScoredChunk(chunk=chunk, score=score, components=base)

    return _make
