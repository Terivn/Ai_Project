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


# ---------------------------------------------------------------- chỉ mục mini
# Dùng chung cho test eval/LLM (không cần fastapi, tokenizer HF hay model thật).
MINI_LAO_DONG = """LUẬT LAO ĐỘNG 2019

Chương I. NHỮNG QUY ĐỊNH CHUNG

Điều 1. Nghỉ thai sản

1. Lao động nữ được nghỉ thai sản trước và sau khi sinh con là 06 tháng; thời gian nghỉ trước khi sinh không quá 02 tháng.
2. Trong thời gian nghỉ thai sản, lao động nữ được hưởng chế độ thai sản theo quy định của pháp luật về bảo hiểm xã hội.

Điều 2. Trách nhiệm của người sử dụng lao động

1. Người sử dụng lao động có trách nhiệm bảo đảm quyền lợi của lao động nữ theo quy định của pháp luật.
2. Nghiêm cấm hành vi phân biệt đối xử trong tuyển dụng và trả lương.
"""


class UnitTokenCounter:
    """Đếm token theo khoảng trắng; giữ test độc lập với HF cache của máy."""

    runtime_limit = 128

    def content_offsets(self, text):
        import re

        return [m.span() for m in re.finditer(r"\S+", text)]

    def count(self, text):
        return len(self.content_offsets(text)) + 2


@pytest.fixture
def mini_rag(tmp_path):
    """Trả ``(settings, index)`` của một chỉ mục nhỏ dựng bằng HashingEmbedder."""
    from legal_rag.config import default_settings
    from legal_rag.index import HashingEmbedder, LegalIndex
    from legal_rag.ingest.pipeline import ingest

    settings = default_settings(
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
        llm_provider="extractive",
    )
    settings.raw_dir.mkdir(parents=True, exist_ok=True)
    (settings.raw_dir / "lao-dong.txt").write_text(MINI_LAO_DONG, encoding="utf-8")
    ingest([settings.raw_dir], settings, token_counter=UnitTokenCounter())
    index = LegalIndex.build(settings, embedder=HashingEmbedder(256), progress=False)
    return settings, index
