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
from ..index.retriever import LegalIndex
from .metrics import (
    QuestionResult,
    aggregate,
    article_key,
    citation_scores,
    contains_snippets,
    full_recall_at_k,
    hit_at_1,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
    to_markdown,
)


def load_questions(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _git_commit() -> str:
    """SHA ngắn của commit hiện tại (rỗng nếu không chạy trong git repo)."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:  # pragma: no cover - môi trường không có git
        return ""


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
    ) -> dict:
        results: list[QuestionResult] = []
        total = len(questions)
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
                answer_mode=ans.mode,
                latency_ms=latency,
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
            else:
                # Câu ngoài miền: chỉ cần hệ thống không khẳng định có căn cứ.
                result.metrics["refusal_correct"] = (
                    0.0 if ans.evidence_sufficient else 1.0
                )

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
        report["settings"] = {
            "embedder": self.settings.embedder,
            "reranker": self.settings.reranker,
            "llm_provider": self.settings.llm_provider,
            "min_confidence": self.settings.min_confidence,
            "fusion": self.settings.fusion,
            "top_k_final": self.settings.top_k_final,
            # Các cờ quyết định kết quả truy hồi — phải ghi để tái lập (#12/R-07).
            "article_ranking": self.settings.article_ranking,
            "expand_parent": self.settings.expand_parent,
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
    ) -> dict:
        questions_path = Path(questions_path)
        questions = load_questions(questions_path)
        report = self.evaluate(questions, k=k, progress=progress)
        # Provenance: cùng dataset/sha256 + commit + cấu hình mới so sánh được.
        report["dataset"] = {
            "path": str(questions_path),
            "sha256": hashlib.sha256(questions_path.read_bytes()).hexdigest(),
            "n_questions": len(questions),
        }
        report["git_commit"] = _git_commit()
        report["generated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        out_dir = Path(out_dir or self.settings.eval_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "results.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (out_dir / "results.md").write_text(to_markdown(report), encoding="utf-8")
        return report
