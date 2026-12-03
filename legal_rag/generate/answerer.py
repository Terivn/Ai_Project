"""Điều phối truy hồi → sinh câu trả lời → gắn trích dẫn."""

from __future__ import annotations

import logging
import re
import time

from ..config import Settings
from ..ingest.token_counter import TokenizerUnavailableError, load_sentence_transformer_token_counter
from ..index.retriever import LegalIndex, SearchResult
from ..types import Answer, Citation
from . import extractive
from .llm import LLMError, build_llm
from .postprocess import is_refusal, rewrite_citation_markers
from .prompts import SYSTEM_PROMPT, build_context, build_user_prompt, refusal_message

logger = logging.getLogger(__name__)


class RAGAnswerer:
    def __init__(
        self,
        settings: Settings,
        index: LegalIndex | None = None,
        *,
        lazy: bool = True,
    ) -> None:
        self.settings = settings
        self._index = index
        self._lazy = lazy
        self.llm = build_llm(settings)

    @property
    def index(self) -> LegalIndex:
        if self._index is None:
            self._index = LegalIndex.load(self.settings)
        return self._index

    # ------------------------------------------------------------------ ask
    def ask(
        self,
        question: str,
        *,
        top_k: int | None = None,
        doc_ids: list[str] | None = None,
        doc_type: str | None = None,
        method: str = "hybrid",
        reranker: str | None = None,
        expand_parent: bool | None = None,
    ) -> Answer:
        t0 = time.perf_counter()
        question = (question or "").strip()
        if not question:
            return Answer(
                question=question,
                answer="Vui lòng nhập câu hỏi.",
                confidence=0.0,
                evidence_sufficient=False,
                mode="extractive",
            )

        result = self.index.search(
            question,
            top_k=top_k,
            doc_ids=doc_ids,
            doc_type=doc_type,
            method=method,
            reranker=reranker,
            expand_parent=expand_parent,
        )
        chunks = result.chunks
        trace = result.trace
        analysis = result.analysis

        if not chunks:
            return Answer(
                question=question,
                answer=refusal_message(),
                confidence=0.0,
                evidence_sufficient=False,
                mode="extractive",
                retrieval=trace,
                latency_ms=(time.perf_counter() - t0) * 1000,
                warnings=["Không truy hồi được đoạn văn bản nào."],
            )

        debug = {
            "retrieved": [c.to_dict(with_text=False) for c in chunks[:10]],
            "doc_hint": analysis.doc_hint,
            "article_ref": analysis.article_ref,
            "question_type": analysis.question_type,
        }
        focus = self._focus_chunks(chunks)

        # --- Trả lời trực tiếp từ Điều được chỉ định: độ tin cậy cao.
        if trace.direct_hit:
            c = chunks[0].chunk
            body = c.raw_text or c.text
            lines = body.splitlines()
            if lines and re.match(r"^Điều\s+\d+", lines[0].strip()):
                body = "\n".join(lines[1:]).strip()
            asks_summary = any(
                k in question.lower()
                for k in ("quy định gì", "nội dung", "gồm những gì", "quy định những gì", "là gì")
            )
            if asks_summary and body:
                text = f"Điều {c.article_no}. {c.article_title} ({c.doc_title}):\n{body[:1800]}"
                selected = []
            else:
                selected = extractive.select_sentences(
                    question,
                    chunks,
                    qtype=analysis.question_type,
                    max_sentences=self.settings.answer_max_sentences,
                )
                text, _ = extractive.compose_answer(selected)
            if not text:
                text = body[:1500]
            citations = [
                Citation(
                    index=1,
                    chunk_id=c.chunk_id,
                    doc_title=c.doc_title,
                    doc_id=c.doc_id,
                    doc_number=c.doc_number,
                    article_no=c.article_no,
                    article_title=c.article_title,
                    chapter=c.chapter,
                    quote=body[:300],
                    source_url=c.source_url,
                )
            ]
            return Answer(
                question=question,
                answer=text,
                citations=citations,
                confidence=0.92,
                evidence_sufficient=True,
                mode="article-lookup",
                retrieval=trace,
                latency_ms=(time.perf_counter() - t0) * 1000,
                warnings=["Tra cứu trực tiếp theo số Điều được nêu trong câu hỏi."],
                debug=debug,
            )

        warnings: list[str] = []
        if self.llm is not None:
            try:
                token_count = None
                if self.settings.max_context_tokens:
                    token_count = load_sentence_transformer_token_counter(
                        self.settings.st_model,
                        revision=self.settings.chunk_tokenizer_revision or None,
                    ).count
                context, used = build_context(
                    focus,
                    self.settings.max_context_chars,
                    max_tokens=self.settings.max_context_tokens,
                    token_count=token_count,
                )
                if not used:
                    warnings.append("Không có nguồn nào phù hợp ngân sách context; đã dùng trích xuất offline.")
                else:
                    raw = self.llm.chat(
                        SYSTEM_PROMPT, build_user_prompt(question, context, analysis)
                    )
                    source_citations = [
                        Citation(
                            index=i,
                            chunk_id=u.chunk.chunk_id,
                            doc_title=u.chunk.doc_title,
                            doc_id=u.chunk.doc_id,
                            doc_number=u.chunk.doc_number,
                            article_no=u.chunk.article_no,
                            article_title=u.chunk.article_title,
                            chapter=u.chunk.chapter,
                            quote=(u.chunk.raw_text or u.chunk.text)[:240],
                            source_url=u.chunk.source_url,
                        )
                        for i, u in enumerate(used, start=1)
                    ]
                    text, citations, pp_warnings = rewrite_citation_markers(raw, source_citations)
                    warnings.extend(pp_warnings)
                    confidence = self._confidence(question, focus, bool(citations))
                    sufficient = (not is_refusal(text)) and confidence >= self.settings.min_confidence
                    if is_refusal(text):
                        sufficient = False
                        confidence = min(confidence, self.settings.min_confidence * 0.8)
                    return Answer(
                        question=question,
                        answer=text or refusal_message(),
                        citations=citations,
                        confidence=confidence,
                        evidence_sufficient=sufficient,
                        mode=f"llm:{self.llm.name}",
                        retrieval=trace,
                        latency_ms=(time.perf_counter() - t0) * 1000,
                        warnings=warnings,
                        debug=debug,
                    )
            except TokenizerUnavailableError as exc:
                logger.warning("Tokenizer không khả dụng, chuyển sang extractive: %s", exc)
                warnings.append(f"Tokenizer không khả dụng ({exc}); đã dùng trích xuất offline.")
            except LLMError as exc:
                logger.warning("LLM lỗi, chuyển sang extractive: %s", exc)
                warnings.append(f"LLM không khả dụng ({exc}); đã dùng trích xuất offline.")

        # --- Extractive offline
        selected = extractive.select_sentences(
            question,
            focus,
            qtype=analysis.question_type,
            max_sentences=self.settings.answer_max_sentences,
        )
        text, citations = extractive.compose_answer(selected)
        confidence = extractive.confidence_score(question, focus, selected)
        sufficient = confidence >= self.settings.min_confidence and bool(citations)
        if not sufficient:
            text = refusal_message()
            citations = []
            warnings.append(
                f"Điểm tin cậy {confidence:.2f} thấp hơn ngưỡng {self.settings.min_confidence:.2f}."
            )
        else:
            warnings.append(
                "Câu trả lời được trích tự động từ văn bản (chế độ offline, không dùng LLM)."
            )
        return Answer(
            question=question,
            answer=text,
            citations=citations,
            confidence=confidence,
            evidence_sufficient=sufficient,
            mode="extractive",
            retrieval=trace,
            latency_ms=(time.perf_counter() - t0) * 1000,
            warnings=warnings,
            debug=debug,
        )

    def _focus_chunks(self, chunks):
        """Giữ các nhóm Điều đủ liên quan để tránh trả lời lan man.

        Chọn tối đa 2 Điều có điểm xấp xỉ Điều dẫn đầu (>= 95%), rồi giữ tối đa
        4 chunk trong mỗi Điều — mỗi khoản/điểm là một chunk nên câu trả lời có
        thể nằm ở khoản thứ 3-4 dù điểm chunk thấp hơn một chút.
        """
        if not chunks:
            return []
        top = chunks[0].score
        cutoff = max(top * 0.95, top - 0.10)
        groups: dict[tuple[str, str], list] = {}
        for c in chunks:
            key = (c.chunk.doc_id, c.chunk.article_no)
            groups.setdefault(key, []).append(c)
        if not groups:
            return chunks[:1]
        ordered = sorted(
            groups.values(),
            key=lambda g: -max(c.score for c in g),
        )
        kept = [g for g in ordered if max(c.score for c in g) >= cutoff][:2] or ordered[:1]
        focus = []
        for group in kept:
            focus.extend(sorted(group, key=lambda c: -c.score)[:4])
        return focus[:8]

    def _confidence(self, question: str, chunks, has_citations: bool) -> float:
        top = chunks[0]
        q_terms = [t for t in extractive._q_terms(question) if len(t) > 1]  # noqa: SLF001
        coverage = float(top.components.get("coverage", 0.0))
        coverage_adj = coverage * min(1.0, len(q_terms) / 2.5)
        bm25 = float(top.components.get("bm25", 0.0))
        bm_norm = bm25 / (bm25 + 8.0) if bm25 > 0 else 0.0
        conf = 0.55 * coverage_adj + 0.30 * bm_norm + (0.10 if has_citations else 0.0)
        return max(0.0, min(1.0, conf))

    # --------------------------------------------------------------- search
    def search(self, question: str, **kwargs) -> SearchResult:
        return self.index.search(question, **kwargs)

    def stats(self) -> dict:
        return self.index.stats()
