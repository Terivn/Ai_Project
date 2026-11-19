"""Legal-RAG — hỏi đáp văn bản pháp luật Việt Nam bằng Retrieval-Augmented Generation.

Hệ thống gồm bốn tầng:

* ``legal_rag.ingest``   — nạp và phân tích cấu trúc văn bản luật;
* ``legal_rag.index``    — BM25 + dense retrieval, fusion và rerank;
* ``legal_rag.generate`` — sinh câu trả lời (trích xuất offline hoặc LLM);
* ``legal_rag.eval``     — đánh giá truy hồi và trích dẫn trên bộ câu hỏi vàng.

Thiết kế bám theo ba tài liệu tham chiếu:

1. Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP*
   (arXiv:2005.11401) — kiến trúc retriever → generator, grounding theo ngữ cảnh.
2. Manning, Raghavan & Schütze, *Introduction to Information Retrieval*
   (Stanford IR book) — BM25, đánh giá Recall@k/MRR/nDCG.
3. Nguyen et al., *Synthetic Data for Vietnamese Legal Retrieval*
   (arXiv:2412.00657) — truy hồi văn bản pháp luật tiếng Việt, dữ liệu tổng hợp.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__", "default_settings"]


def __getattr__(name: str):
    # Import muộn để ``import legal_rag`` không kéo theo numpy/torch.
    if name == "default_settings":
        from .config import default_settings as _default_settings

        return _default_settings
    raise AttributeError(f"module 'legal_rag' has no attribute {name!r}")
