"""Điều phối truy hồi → sinh câu trả lời → gắn trích dẫn."""

from __future__ import annotations

import logging
import re
import time

from ..config import Settings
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
            # Hai cờ độc lập: article_ranking chỉ xếp hạng lại theo Điều,
            # expand_parent mới quyết định mở rộng lên toàn Điều. Trước đây
            # ``or article_ranking`` khiến ablation không tách được hai yếu tố.
            expand_parent=expand_parent if expand_parent is not None else self.settings.expand_parent,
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
            # Ghép **toàn bộ** chunk của Điều (không chỉ chunks[0]); nếu có
            # parent thì lookup đã trả parent duy nhất. Chunk không parent được
            # ghép theo order và khử phần overlap giữa các nhóm khoản.
            article_chunks = sorted(chunks, key=lambda x: x.chunk.order)
            c = article_chunks[0].chunk
            body = self._merge_article_text(article_chunks)
            lines = body.splitlines()
            if lines and re.match(r"^Điều\s+\d+", lines[0].strip()):
                body = "\n".join(lines[1:]).strip()
            asks_summary = any(
                k in question.lower()
                for k in ("quy định gì", "nội dung", "gồm những gì", "quy định những gì", "là gì")
            )
            warnings = ["Tra cứu trực tiếp theo số Điều được nêu trong câu hỏi."]
            if asks_summary and body:
                limit = 4000
                snippet = body[:limit]
                if len(body) > limit:
                    warnings.append(
                        f"Đã rút gọn nội dung Điều còn {limit} ký tự để hiển thị; "
                        "toàn văn vẫn có trong chỉ mục."
                    )
                text = f"Điều {c.article_no}. {c.article_title} ({c.doc_title}):\n{snippet}"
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
                        quote=snippet[:300],
                        source_url=c.source_url,
                    )
                ]
            else:
                selected = extractive.select_sentences(
                    question,
                    article_chunks,
                    qtype=analysis.question_type,
                    max_sentences=self.settings.answer_max_sentences,
                )
                # compose_answer gắn citation theo chunk thực sự chứa câu được
                # chọn, không mặc định chunks[0].
                text, citations = extractive.compose_answer(selected)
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
                warnings=warnings,
                debug=debug,
            )

        warnings: list[str] = []
        if self.llm is not None:
            try:
                context, used = build_context(focus, self.settings.max_context_chars)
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

    @staticmethod
    def _merge_article_text(chunks) -> str:
        """Ghép toàn bộ chunk của một Điều, khử phần overlap giữa các nhóm.

        Chunker giữ lại một số khoản cuối của nhóm trước ở nhóm sau để không mất
        ngữ cảnh, nên nối thẳng ``raw_text`` sẽ lặp. Ta tìm phần hậu tố/tiền tố
        trùng dài nhất (>= 20 ký tự) rồi mới nối.
        """
        out = ""
        for sc in sorted(chunks, key=lambda x: x.chunk.order):
            part = (sc.chunk.raw_text or sc.chunk.text).strip()
            if not part:
                continue
            if not out:
                out = part
                continue
            overlap = 0
            for size in range(min(len(out), len(part)), 19, -1):
                if out[-size:] == part[:size]:
                    overlap = size
                    break
            out = out + part[overlap:] if overlap else out + "\n" + part
        return out

    def _focus_chunks(self, chunks):
        """Giữ các nhóm Điều đủ liên quan để tránh trả lời lan man.

        Chọn tối đa 2 Điều có điểm xấp xỉ Điều dẫn đầu (>= 95%), rồi giữ tối đa
        4 chunk trong mỗi Điều — mỗi khoản/điểm là một chunk nên câu trả lời có
        thể nằm ở khoản thứ 3-4 dù điểm chunk thấp hơn một chút.

        Khi article-level ranking bật, dùng ``article_score`` do retriever gán
        để không xếp lại Điều chỉ bằng chunk score (điểm Điều và điểm chunk có
        thể ngược nhau). Fallback chunk không có ``article_no`` được coi là
        nhóm riêng, không gộp thành một "Điều rỗng".
        """
        if not chunks:
            return []
        # Văn bản không có cấu trúc Điều: giữ theo điểm chunk, tối đa 8.
        if sum(1 for c in chunks if c.chunk.article_no) < 2:
            return sorted(chunks, key=lambda c: -c.score)[:8]

        groups: dict[tuple[str, str], list] = {}
        for c in chunks:
            key = (
                (c.chunk.doc_id, c.chunk.article_no)
                if c.chunk.article_no
                else (c.chunk.doc_id, f"__chunk__{c.chunk.chunk_id}")
            )
            groups.setdefault(key, []).append(c)

        def group_score(group: list) -> float:
            scores = [
                c.components["article_score"]
                for c in group
                if "article_score" in c.components
            ]
            return max(scores) if scores else max(c.score for c in group)

        ordered = sorted(groups.values(), key=lambda g: -group_score(g))
        top = group_score(ordered[0])
        cutoff = max(top * 0.95, top - 0.10)
        kept = [g for g in ordered if group_score(g) >= cutoff][:2] or ordered[:1]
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
