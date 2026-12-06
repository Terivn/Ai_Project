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
from .claims import MIN_KEPT_CHARS, ClaimReport, SourceInfo, verify_claims
from .errors import safe_error_summary
from .llm import LLMError, build_llm
from .postprocess import is_refusal, rewrite_citation_markers
from .prompts import SYSTEM_PROMPT, build_context, build_user_prompt, refusal_message

logger = logging.getLogger(__name__)

CLAIM_GUARD_WARNING = "LLM claim không được nguồn hỗ trợ; đã fallback/loại bỏ."


class ClaimGuardRejected(LLMError):
    """Câu trả lời LLM có quá ít claim được nguồn hỗ trợ → fallback extractive (#5)."""

    error_type = "claim_guard"

    def __init__(self, message: str, report: ClaimReport) -> None:
        super().__init__(message)
        self.report = report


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
        """Trả lời câu hỏi; đo riêng thời gian truy hồi và sinh câu trả lời."""
        timing: dict[str, float] = {}
        t0 = time.perf_counter()
        answer = self._ask(
            question,
            top_k=top_k,
            doc_ids=doc_ids,
            doc_type=doc_type,
            method=method,
            reranker=reranker,
            expand_parent=expand_parent,
            timing=timing,
        )
        total_ms = (time.perf_counter() - t0) * 1000
        answer.latency_ms = total_ms
        answer.retrieval_ms = timing.get("retrieval_ms", 0.0)
        answer.generation_ms = max(0.0, total_ms - answer.retrieval_ms)
        answer.llm_used = answer.mode.startswith("llm:")
        return answer

    def _ask(
        self,
        question: str,
        *,
        top_k: int | None = None,
        doc_ids: list[str] | None = None,
        doc_type: str | None = None,
        method: str = "hybrid",
        reranker: str | None = None,
        expand_parent: bool | None = None,
        timing: dict[str, float] | None = None,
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
        if timing is not None:
            timing["retrieval_ms"] = (time.perf_counter() - t0) * 1000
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
            "retrieved": [
                {**c.to_dict(with_text=False), "text": (c.chunk.text or "")[:600]}
                for c in chunks[: top_k if top_k is not None else self.settings.top_k_final]
            ],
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
                # Cite từng chunk thực sự đóng góp vào phần tóm tắt; quote lấy
                # từ đúng chunk được cite, không lấy từ chuỗi đã ghép.
                citations = self._chunk_citations(article_chunks)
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
                    citations = self._chunk_citations(article_chunks)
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
        llm_fallback = False
        llm_error = ""
        llm_error_type = ""
        llm_ms = 0.0
        llm_usage: dict[str, int] | None = None
        claim_report: ClaimReport | None = None
        if self.llm is not None:
            t_llm = time.perf_counter()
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
                    llm_fallback = True
                    warnings.append("Không có nguồn nào phù hợp ngân sách context; đã dùng trích xuất offline.")
                else:
                    raw = self.llm.chat(
                        SYSTEM_PROMPT, build_user_prompt(question, context, analysis)
                    )
                    llm_ms = (time.perf_counter() - t_llm) * 1000
                    # Ghi token ngay sau khi gọi: câu bị claim guard loại vẫn đã tốn token.
                    usage = getattr(self.llm, "last_usage", None)
                    llm_usage = dict(usage) if isinstance(usage, dict) else None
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
                    # --- Claim-level guard (#5): đối chiếu từng câu LLM với chunk nó dẫn.
                    sources = {
                        i: SourceInfo(
                            text=" ".join(
                                x
                                for x in (
                                    u.chunk.doc_title,
                                    u.chunk.doc_number,
                                    f"Điều {u.chunk.article_no}." if u.chunk.article_no else "",
                                    u.chunk.article_title,
                                    u.chunk.raw_text or u.chunk.text,
                                )
                                if x
                            ),
                            article_no=str(u.chunk.article_no or ""),
                            clause=str(u.chunk.clause or ""),
                        )
                        for i, u in enumerate(used, start=1)
                    }
                    claim_report = verify_claims(raw, sources)
                    claim_guard = "passed"
                    flagged = claim_report.flagged_claims
                    if is_refusal(raw):
                        if flagged:
                            # (#36 R-01) Cụm từ chối không miễn kiểm tra: LLM từ chối
                            # nhưng kèm claim bị gắn cờ → không trả nguyên văn. Giữ
                            # quyết định từ chối (không fallback extractive) bằng thông
                            # báo chuẩn do chương trình sinh, không chứa nội dung LLM.
                            reasons = sorted({r for c in flagged for r in c.reasons})[:3]
                            raw = refusal_message()
                            claim_guard = "filtered"
                            warnings.append(
                                f"{CLAIM_GUARD_WARNING} LLM từ chối nhưng kèm {len(flagged)} "
                                "câu không được nguồn hỗ trợ; đã thay bằng thông báo từ chối chuẩn"
                                + (f" ({'; '.join(reasons)})." if reasons else ".")
                            )
                        else:
                            # Refusal đúng mẫu: mọi câu đều đã qua verifier mà không
                            # bị gắn cờ → giữ nguyên, không fallback.
                            claim_guard = "refusal"
                    elif claim_report.needs_guard:
                        kept = claim_report.supported_text()
                        reasons = sorted(
                            {r for c in claim_report.claims for r in c.reasons}
                        )[:3]
                        if len(kept) < MIN_KEPT_CHARS:
                            raise ClaimGuardRejected(
                                "claim_support="
                                f"{claim_report.claim_support:.2f}; " + "; ".join(reasons),
                                claim_report,
                            )
                        raw = kept
                        claim_guard = "filtered"
                        removed = sum(
                            1 for c in claim_report.claims if not (c.markers and c.supported)
                        )
                        warnings.append(
                            f"{CLAIM_GUARD_WARNING} Đã bỏ {removed} câu không được nguồn hỗ trợ"
                            + (f" ({'; '.join(reasons)})." if reasons else ".")
                        )
                    elif flagged:
                        # (#36 R-02) Tổng claim_support vẫn đạt ngưỡng nhưng verifier đã
                        # gắn cờ một số claim (vd. sai Điều/Khoản) → bỏ đúng các claim
                        # đó, giữ phần còn lại. Không đổi công thức metric hay ngưỡng.
                        reasons = sorted({r for c in flagged for r in c.reasons})[:3]
                        kept = claim_report.without_flagged(raw)
                        if len(kept) < MIN_KEPT_CHARS:
                            raise ClaimGuardRejected(
                                "claim_support="
                                f"{claim_report.claim_support:.2f}; " + "; ".join(reasons),
                                claim_report,
                            )
                        raw = kept
                        claim_guard = "filtered"
                        warnings.append(
                            f"{CLAIM_GUARD_WARNING} Đã bỏ {len(flagged)} câu không được nguồn hỗ trợ"
                            + (f" ({'; '.join(reasons)})." if reasons else ".")
                        )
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
                        llm_ms=llm_ms,
                        llm_usage=llm_usage,
                        citation_faithfulness=claim_report.citation_faithfulness,
                        claim_support=claim_report.claim_support,
                        claim_guard=claim_guard,
                        retrieval=trace,
                        latency_ms=(time.perf_counter() - t0) * 1000,
                        warnings=warnings,
                        debug=debug,
                    )
            except TokenizerUnavailableError as exc:
                logger.warning("Tokenizer không khả dụng, chuyển sang extractive: %s", exc)
                warnings.append(f"Tokenizer không khả dụng ({exc}); đã dùng trích xuất offline.")
                llm_fallback = True
            except LLMError as exc:
                llm_error = safe_error_summary(exc)
                if isinstance(exc, ClaimGuardRejected):
                    # Lý do do claim guard tự sinh từ báo cáo kiểm chứng, không
                    # phải nội dung nhà cung cấp trả về.
                    logger.warning("Claim guard loại câu trả lời LLM: %s", exc)
                    warnings.append(
                        f"{CLAIM_GUARD_WARNING} Đã dùng trích xuất offline ({exc})."
                    )
                else:
                    # Không đưa thông báo gốc (có thể chứa body của nhà cung cấp)
                    # ra API/báo cáo/log: chỉ tên lớp, loại lỗi và mã HTTP (#33 R-01).
                    logger.warning("LLM lỗi, chuyển sang extractive: %s", llm_error)
                    warnings.append(f"LLM không khả dụng ({llm_error}); đã dùng trích xuất offline.")
                llm_fallback = True
                llm_error_type = getattr(exc, "error_type", "error")
                llm_ms = (time.perf_counter() - t_llm) * 1000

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
            llm_fallback=llm_fallback,
            llm_error=llm_error,
            llm_error_type=llm_error_type,
            llm_ms=llm_ms,
            llm_usage=llm_usage,
            # Khi fallback vì claim guard, vẫn ghi điểm của câu trả lời LLM bị loại
            # để báo cáo so sánh LLM/extractive (#5, #18).
            citation_faithfulness=claim_report.citation_faithfulness if claim_report else None,
            claim_support=claim_report.claim_support if claim_report else None,
            claim_guard="fallback" if llm_error_type == "claim_guard" else "",
            retrieval=trace,
            latency_ms=(time.perf_counter() - t0) * 1000,
            warnings=warnings,
            debug=debug,
        )

    @staticmethod
    def _chunk_citations(chunks, *, quote_chars: int = 300):
        """Citation cho từng chunk thực sự đóng góp vào câu trả lời.

        Quote luôn lấy từ đúng ``raw_text`` của chunk được cite, không lấy từ
        chuỗi đã ghép (chuỗi này có thể chứa nội dung của chunk khác).
        """
        citations = []
        for i, sc in enumerate(chunks, start=1):
            ch = sc.chunk
            source = (ch.raw_text or ch.text or "").strip()
            citations.append(
                Citation(
                    index=i,
                    chunk_id=ch.chunk_id,
                    doc_title=ch.doc_title,
                    doc_id=ch.doc_id,
                    doc_number=ch.doc_number,
                    article_no=ch.article_no,
                    article_title=ch.article_title,
                    chapter=ch.chapter,
                    quote=source[:quote_chars],
                    source_url=ch.source_url,
                )
            )
        return citations

    @staticmethod
    def _merge_article_text(chunks) -> str:
        """Ghép toàn bộ chunk của một Điều, khử phần overlap giữa các nhóm.

        Chunker giữ lại một số khoản cuối của nhóm trước ở nhóm sau để không mất
        ngữ cảnh, nên nối thẳng ``raw_text`` sẽ lặp. Ưu tiên khử theo **ranh
        giới dòng/khoản** vì chunker giữ nguyên đơn vị Khoản; chỉ fallback sang
        so khớp hậu tố/tiền tố ký tự khi chunk không line-aligned. Ngưỡng ký tự
        cố định 20 không đủ cho các khoản ngắn (ví dụ "2. Đất ở.").
        """
        out = ""
        for sc in sorted(chunks, key=lambda x: x.chunk.order):
            part = (sc.chunk.raw_text or sc.chunk.text).strip()
            if not part:
                continue
            if not out:
                out = part
                continue

            # 1) Khử overlap theo dòng: tìm k dòng cuối của ``out`` trùng k dòng
            #    đầu của ``part``. Yêu cầu ít nhất một dòng không rỗng để tránh
            #    coi hai dòng trống là overlap.
            out_lines = out.splitlines()
            part_lines = part.splitlines()
            overlap_lines = 0
            for size in range(min(len(out_lines), len(part_lines)), 0, -1):
                tail = [line.strip() for line in out_lines[-size:]]
                head = [line.strip() for line in part_lines[:size]]
                if tail == head and any(head):
                    overlap_lines = size
                    break
            if overlap_lines:
                rest = "\n".join(part_lines[overlap_lines:]).strip()
                out = out + ("\n" + rest if rest else "")
                continue

            # 2) Fallback ký tự cho chunk không line-aligned.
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
        # Chỉ dùng fast path khi **không** chunk nào là Điều. Nếu có ít nhất
        # một Điều (kể cả danh sách hỗn hợp 1 Điều + fallback), phải đi qua
        # group_score để không bỏ ``article_score`` của Điều.
        if not any(c.chunk.article_no for c in chunks):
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
