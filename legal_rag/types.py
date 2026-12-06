"""Các kiểu dữ liệu dùng chung trong pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


@dataclass
class LegalDocument:
    doc_id: str
    title: str
    doc_number: str = ""
    doc_type: str = ""
    issuer: str = ""
    issue_date: str = ""
    effective_date: str = ""
    source_url: str = ""
    text: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    """Một đơn vị truy hồi.

    Mỗi chunk luôn kèm "context header" (tên văn bản, chương, điều) để câu trả
    lời có thể trích dẫn đúng vị trí pháp lý.
    """

    chunk_id: str
    doc_id: str
    text: str                # text dùng để embed / hiển thị cho LLM
    raw_text: str = ""       # text gốc, không kèm header
    doc_title: str = ""
    doc_number: str = ""
    doc_type: str = ""
    chapter: str = ""
    section: str = ""
    article_no: str = ""
    article_title: str = ""
    clause: str = ""
    parent_id: str = ""
    order: int = 0
    char_start: int = 0
    char_end: int = 0
    source_url: str = ""
    token_count: int = 0  # complete retrieval/parent text, including special tokens
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Chunk":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    source: str = "fused"
    components: dict[str, float] = field(default_factory=dict)

    def to_dict(self, with_text: bool = True) -> dict[str, Any]:
        d: dict[str, Any] = {
            "chunk_id": self.chunk.chunk_id,
            "score": round(float(self.score), 6),
            "source": self.source,
            "components": {k: round(float(v), 6) for k, v in self.components.items()},
            "doc_id": self.chunk.doc_id,
            "doc_title": self.chunk.doc_title,
            "article_no": self.chunk.article_no,
            "article_title": self.chunk.article_title,
            "chapter": self.chunk.chapter,
            "source_url": self.chunk.source_url,
        }
        if with_text:
            d["text"] = self.chunk.text
        return d


@dataclass
class Citation:
    index: int
    chunk_id: str
    doc_title: str
    doc_id: str = ""
    doc_number: str = ""
    article_no: str = ""
    article_title: str = ""
    chapter: str = ""
    quote: str = ""
    source_url: str = ""

    def label(self) -> str:
        parts = [self.doc_title or self.doc_number or self.chunk_id]
        if self.article_no:
            parts.append(f"Điều {self.article_no}")
        return " – ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["label"] = self.label()
        return d


@dataclass
class RetrievalTrace:
    method: str = "hybrid"
    candidates_bm25: int = 0
    candidates_dense: int = 0
    reranked: str = "none"
    took_ms: float = 0.0
    query_terms: list[str] = field(default_factory=list)
    expanded_terms: list[str] = field(default_factory=list)
    filters: dict[str, Any] = field(default_factory=dict)
    direct_hit: str | None = None
    article_ranking: bool = False
    soft_filtered: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Answer:
    question: str
    answer: str
    citations: list[Citation] = field(default_factory=list)
    confidence: float = 0.0
    evidence_sufficient: bool = True
    mode: str = "extractive"
    llm_fallback: bool = False
    retrieval: RetrievalTrace = field(default_factory=RetrievalTrace)
    latency_ms: float = 0.0
    # Tách thời gian để báo cáo eval không gộp truy hồi với sinh câu trả lời (#1).
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    # ``llm_used`` = câu trả lời thực sự do LLM sinh; ``llm_error`` = loại + mô tả
    # ngắn của lỗi LLM khi phải fallback (không bao giờ chứa API key).
    llm_used: bool = False
    llm_error: str = ""
    # #4: loại lỗi LLM (config/timeout/rate_limit/server/connection/budget) và
    # tổng thời gian đã dành cho LLM, kể cả thử lại.
    llm_error_type: str = ""
    llm_ms: float = 0.0
    # #6: số token của lần gọi LLM (kể cả khi câu trả lời sau đó bị claim guard
    # loại), ``None`` khi không gọi LLM hoặc nhà cung cấp không trả ``usage``.
    llm_usage: dict[str, int] | None = None
    # #5: kiểm chứng claim của câu trả lời LLM. ``None`` = không áp dụng
    # (extractive/tra cứu Điều). claim_guard: passed | filtered | fallback | refusal.
    citation_faithfulness: float | None = None
    claim_support: float | None = None
    claim_guard: str = ""
    warnings: list[str] = field(default_factory=list)
    debug: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "citations": [c.to_dict() for c in self.citations],
            "confidence": round(float(self.confidence), 4),
            "evidence_sufficient": self.evidence_sufficient,
            "mode": self.mode,
            "llm_fallback": self.llm_fallback,
            "llm_used": self.llm_used,
            "llm_error": self.llm_error,
            "llm_error_type": self.llm_error_type,
            "llm_ms": round(float(self.llm_ms), 2),
            "llm_usage": self.llm_usage,
            "citation_faithfulness": (
                None if self.citation_faithfulness is None else round(float(self.citation_faithfulness), 4)
            ),
            "claim_support": None if self.claim_support is None else round(float(self.claim_support), 4),
            "claim_guard": self.claim_guard,
            "retrieval": self.retrieval.to_dict(),
            "latency_ms": round(float(self.latency_ms), 2),
            "retrieval_ms": round(float(self.retrieval_ms), 2),
            "generation_ms": round(float(self.generation_ms), 2),
            "warnings": self.warnings,
            "debug": self.debug,
        }


QuestionType = Literal["definition", "duration", "amount", "age", "yesno", "procedure", "general"]
