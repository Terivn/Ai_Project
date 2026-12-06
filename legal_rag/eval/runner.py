# -*- coding: utf-8 -*-
"""Chạy bộ câu hỏi vàng và xuất báo cáo đánh giá."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from ..config import Settings
from ..generate.answerer import RAGAnswerer
from ..index.manifest import manifest_identity, read_index_manifest
from ..index.retriever import LegalIndex
from .metrics import (
    QuestionResult,
    aggregate,
    article_key,
    citation_scores,
    contains_snippets,
    full_recall_at_k,
    hit_at_1,
    joint_proxy,
    joint_strict,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
    to_markdown,
)


def _parse_questions(text: str) -> list[dict]:
    return [json.loads(line) for line in (raw.strip() for raw in text.splitlines()) if line]


def load_questions(path: str | Path) -> list[dict]:
    return _parse_questions(Path(path).read_text(encoding="utf-8"))


def _git_info() -> dict[str, str]:
    """``commit`` (SHA đầy đủ), ``short`` và ``state``: clean | dirty | unknown.

    Không lấy được trạng thái thì ghi ``unknown``, không mặc định là clean
    (#33 R-02). ``dirty`` chỉ xét file đã được git theo dõi.
    """
    root = Path(__file__).resolve().parents[2]

    def run(*args: str) -> str:
        return subprocess.check_output(
            ["git", *args], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()

    try:
        full = run("rev-parse", "HEAD")
    except Exception:  # pragma: no cover - môi trường không có git
        return {"commit": "", "short": "", "state": "unknown"}
    try:
        state = "dirty" if run("status", "--porcelain", "--untracked-files=no") else "clean"
    except Exception:  # pragma: no cover
        state = "unknown"
    return {"commit": full, "short": full[:7], "state": state}


def _git_commit(info: dict[str, str] | None = None) -> str:
    """SHA ngắn, thêm ``+dirty`` nếu có thay đổi chưa commit (rỗng nếu không có git)."""
    info = info or _git_info()
    short = info.get("short", "")
    return f"{short}+dirty" if short and info.get("state") == "dirty" else short


def _manifest_hash(index_dir: str | Path) -> str:
    """sha256 đầy đủ của ``manifest.json`` chuẩn hoá — định danh chỉ mục đã dùng để đo.

    Dùng đúng contract và cách băm của ``/health`` (``legal_rag/index/manifest.py``,
    #33 R-02): manifest không phải object, hoặc thiếu/sai kiểu ``n_chunks``,
    ``n_docs``, ``n_parents`` thì không có hash, như ``/health`` báo degraded. Băm
    JSON chuẩn hoá nên CRLF/LF cho cùng giá trị; 12 ký tự đầu là ``index_version``.
    """
    return manifest_identity(read_index_manifest(index_dir), None)


def _retrieved_keys(debug: dict) -> list[tuple[str, str]]:
    keys = []
    for item in debug.get("retrieved", []) or []:
        keys.append(article_key(item.get("doc_id", ""), item.get("article_no", "")))
    return keys


class Evaluator:
    def __init__(
        self,
        settings: Settings,
        *,
        index: LegalIndex | None = None,
        answerer: RAGAnswerer | None = None,
    ) -> None:
        self.settings = settings
        self.index = index or LegalIndex.load(settings)
        # Định danh chỉ mục lấy **lúc nạp**, không phải lúc ghi báo cáo, để báo
        # cáo không nhận nhầm manifest bị thay trong lúc chạy (#33 R-02).
        self.index_manifest_hash = _manifest_hash(settings.index_dir)
        self.answerer = answerer or RAGAnswerer(settings, index=self.index)

    def evaluate(
        self,
        questions: list[dict],
        *,
        k: int = 10,
        progress: bool = True,
        method: str = "hybrid",
        reranker: str | None = None,
        expand_parent: bool | None = None,
        warmup: int = 0,
    ) -> dict:
        results: list[QuestionResult] = []
        total = len(questions)
        # Warmup: chạy vài câu đầu (không tính điểm, không tính độ trễ) để nạp
        # model/cache trước khi đo — tránh câu đầu tiên làm lệch p95.
        warmup_requested = max(0, int(warmup or 0))
        warmup_rows = questions[:warmup_requested]
        for row in warmup_rows:
            self.answerer.ask(
                str(row.get("question", "")).strip(),
                top_k=k,
                method=method,
                reranker=reranker,
                expand_parent=expand_parent,
            )
        warmup = len(warmup_rows)  # số lượt thực sự chạy (#33 R-03)
        for i, row in enumerate(questions, start=1):
            qid = str(row.get("id") or f"q{i:02d}")
            question = str(row.get("question", "")).strip()
            answerable = bool(row.get("answerable", True))
            doc_id = str(row.get("doc_id") or "")
            gold = {
                article_key(doc_id, str(a))
                for a in (row.get("gold_articles") or [])
                if str(a).strip()
            }
            t0 = time.perf_counter()
            ans = self.answerer.ask(
                question,
                top_k=k,
                method=method,
                reranker=reranker,
                expand_parent=expand_parent,
            )
            latency = (time.perf_counter() - t0) * 1000
            retrieval_ms = float(getattr(ans, "retrieval_ms", 0.0) or 0.0)

            retrieved = _retrieved_keys(ans.debug)
            citations = [
                article_key(c.doc_id or c.chunk_id.split("::")[0], c.article_no)
                for c in ans.citations
            ]
            result = QuestionResult(
                id=qid,
                question=question,
                category=str(row.get("category") or ""),
                answerable=answerable,
                gold_articles=[str(a) for a in (row.get("gold_articles") or [])],
                doc_id=doc_id,
                retrieved=[
                    {"doc_id": d, "article_no": a}
                    for d, a in retrieved
                ],
                citations=[
                    {"doc_id": d, "article_no": a} for d, a in citations
                ],
                answer=ans.answer,
                confidence=ans.confidence,
                evidence_sufficient=ans.evidence_sufficient,
                latency_ms=latency,
                retrieval_ms=retrieval_ms,
                generation_ms=max(0.0, latency - retrieval_ms),
                answer_mode=ans.mode,
                llm_used=bool(getattr(ans, "llm_used", ans.mode.startswith("llm:"))),
                llm_fallback=bool(ans.llm_fallback),
                llm_error=str(getattr(ans, "llm_error", "") or ""),
                llm_error_type=str(getattr(ans, "llm_error_type", "") or ""),
                llm_ms=float(getattr(ans, "llm_ms", 0.0) or 0.0),
                llm_usage=(
                    dict(ans.llm_usage) if isinstance(getattr(ans, "llm_usage", None), dict) else None
                ),
                citation_faithfulness=getattr(ans, "citation_faithfulness", None),
                claim_support=getattr(ans, "claim_support", None),
                claim_guard=str(getattr(ans, "claim_guard", "") or ""),
                warnings=list(ans.warnings),
            )

            if answerable:
                result.metrics.update(
                    {
                        f"recall@{k}": recall_at_k(retrieved, gold, k),
                        f"full_recall@{k}": full_recall_at_k(retrieved, gold, k),
                        f"mrr@{k}": reciprocal_rank(retrieved, gold, k),
                        f"ndcg@{k}": ndcg_at_k(retrieved, gold, k),
                        "hit@1": hit_at_1(retrieved, gold),
                    }
                )
                precision, recall, f1 = citation_scores(citations, gold)
                result.metrics.update(
                    {
                        "citation_precision": precision,
                        "citation_recall": recall,
                        "citation_f1": f1,
                    }
                )
                contains_all, contains_rate = contains_snippets(
                    ans.answer, list(row.get("answer_contains") or [])
                )
                result.metrics["contains_all"] = 1.0 if contains_all else 0.0
                result.metrics["contains_rate"] = contains_rate
                # article_hit@1 = Điều top-1 của truy hồi (tách khỏi citation);
                # gold_coverage@k = tỷ lệ Điều vàng có trong top-k (#2).
                result.metrics["article_hit@1"] = result.metrics["hit@1"]
                result.metrics[f"gold_coverage@{k}"] = result.metrics[f"full_recall@{k}"]
                result.metrics["joint_proxy"] = joint_proxy(
                    result.metrics["hit@1"], precision, result.metrics["contains_all"]
                )
                # Câu trả lời do LLM sinh thì joint_strict đòi thêm claim_support
                # >= 0.7 (#5); extractive trích nguyên văn nên không áp dụng.
                llm_claim = result.claim_support if result.llm_used else None
                result.metrics["joint_strict"] = joint_strict(
                    result.metrics[f"full_recall@{k}"],
                    recall,
                    len(gold),
                    result.metrics["contains_all"],
                    claim_support=llm_claim,
                )
                if result.claim_support is not None:
                    result.metrics["claim_support"] = float(result.claim_support)
                    result.metrics["citation_faithfulness"] = float(
                        result.citation_faithfulness or 0.0
                    )
            else:
                # Câu ngoài miền: chỉ cần hệ thống không khẳng định có căn cứ.
                result.metrics["refusal_correct"] = (
                    0.0 if ans.evidence_sufficient else 1.0
                )

            # Hành vi mong đợi (#3): answer / refuse / clarify, chấm riêng từng loại.
            behavior = str(row.get("expected_behavior") or ("answer" if answerable else "refuse"))
            result.expected_behavior = behavior
            if behavior == "answer":
                ok = ans.evidence_sufficient and result.metrics.get("contains_all", 0.0) >= 1.0
            elif behavior == "clarify":
                # Chấp nhận hỏi lại hoặc từ chối có giải thích; không chấp nhận
                # khẳng định một câu trả lời khi câu hỏi thiếu dữ kiện.
                ok = (not ans.evidence_sufficient) or ans.mode == "clarify"
            else:
                ok = not ans.evidence_sufficient
            result.metrics["behavior_correct"] = 1.0 if ok else 0.0

            results.append(result)
            if progress:
                status = ""
                if answerable:
                    status = (
                        f"hit@1={result.metrics.get('hit@1', 0):.0f} "
                        f"citeP={result.metrics.get('citation_precision', 0):.2f}"
                    )
                else:
                    status = "refused" if not ans.evidence_sufficient else "FALSE-ANSWER"
                print(f"[{i:02d}/{total}] {qid}: {status} ({latency:.0f} ms)")

        report = aggregate(results, k=k)
        report["warmup"] = warmup
        report["warmup_requested"] = warmup_requested
        llm = getattr(self.answerer, "llm", None)
        report["settings"] = {
            # Chế độ **cấu hình** của answerer (có client LLM hay không), không
            # phải giá trị trong .env. Chế độ thực tế từng câu nằm ở
            # ``generation.mode_counts`` / ``generation.mode_effective``.
            "mode": f"llm:{llm.name}" if llm is not None else "extractive",
            # method/reranker/expand_parent: giá trị thực sự truyền cho ``ask``
            # (tham số của evaluate(), #28); None nghĩa là lấy từ settings.
            "method": method,
            "llm": (
                f"{self.settings.llm_provider} / {self.settings.llm_model}"
                if llm is not None
                else "không dùng"
            ),
            "embedder": self.settings.embedder,
            "reranker": reranker if reranker is not None else self.settings.reranker,
            "llm_provider": self.settings.llm_provider,
            "min_confidence": self.settings.min_confidence,
            "fusion": self.settings.fusion,
            "top_k_final": self.settings.top_k_final,
            # Các cờ quyết định kết quả truy hồi — phải ghi để tái lập (#12/R-07).
            "article_ranking": self.settings.article_ranking,
            "expand_parent": (
                expand_parent if expand_parent is not None else self.settings.expand_parent
            ),
            "allow_soft_filter": self.settings.allow_soft_filter,
            "query_expansion": self.settings.query_expansion,
        }
        report["index"] = self.index.stats()
        return report

    def run(
        self,
        questions_path: str | Path,
        *,
        out_dir: str | Path | None = None,
        k: int = 10,
        progress: bool = True,
        warmup: int = 0,
        method: str = "hybrid",
    ) -> dict:
        questions_path = Path(questions_path)
        # Đọc bộ câu hỏi **một lần**: sha256 tính trên đúng byte đã dùng để chấm,
        # không đọc lại file sau khi chạy (#33 R-02).
        raw = questions_path.read_bytes()
        dataset_sha = hashlib.sha256(raw).hexdigest()
        questions = _parse_questions(raw.decode("utf-8"))
        git = _git_info()
        # ``method`` cho phép so sánh BM25/dense/hybrid trên cùng chỉ mục (#6);
        # giá trị được ghi vào ``settings.method`` của báo cáo.
        report = self.evaluate(questions, k=k, progress=progress, warmup=warmup, method=method)
        # Provenance: cùng dataset/sha256 + commit + cấu hình mới so sánh được.
        try:
            shown_path = questions_path.resolve().relative_to(Path(self.settings.root_dir).resolve())
        except ValueError:
            shown_path = questions_path
        report["dataset"] = {
            "path": shown_path.as_posix(),
            "sha256": dataset_sha,
            "n_questions": len(questions),
        }
        report["git"] = git
        report["git_commit"] = _git_commit(git)
        report["index_manifest_hash"] = self.index_manifest_hash
        # File trên đĩa đổi trong lúc chạy: giữ định danh lúc nạp, ghi cảnh báo.
        provenance_warnings = []
        try:
            now_sha = hashlib.sha256(questions_path.read_bytes()).hexdigest()
        except OSError:
            now_sha = ""
        if now_sha != dataset_sha:
            provenance_warnings.append(
                "Bộ câu hỏi trên đĩa đã thay đổi trong lúc chạy; sha256 trong báo cáo "
                "là của bản đã dùng để chấm."
            )
        if _manifest_hash(self.settings.index_dir) != self.index_manifest_hash:
            provenance_warnings.append(
                "manifest.json của chỉ mục đã thay đổi sau khi nạp; hash trong báo cáo "
                "là của bản lúc nạp."
            )
        if git.get("state") != "clean":
            provenance_warnings.append(
                f"Trạng thái git: {git.get('state')} — số liệu có thể không ứng đúng commit."
            )
        report["provenance_warnings"] = provenance_warnings
        report["generated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        out_dir = Path(out_dir or self.settings.eval_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "results.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (out_dir / "results.md").write_text(to_markdown(report), encoding="utf-8")
        return report
