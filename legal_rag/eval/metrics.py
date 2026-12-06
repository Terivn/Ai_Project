# -*- coding: utf-8 -*-
"""Các thước đo đánh giá cho hệ thống Legal-RAG.

Bộ thước đo bám theo Chương 8 (*Evaluation in Information Retrieval*) của
*Introduction to Information Retrieval* (Manning, Raghavan, Schütze):

* Recall@k — tỷ lệ câu hỏi có ít nhất một Điều đúng trong top-k;
* MRR@k — nghịch đảo thứ hạng của Điều đúng đầu tiên;
* nDCG@k — chuẩn hoá theo vị trí, phù hợp khi một câu hỏi có nhiều Điều đúng;
* Hit@1 — độ chính xác của kết quả đứng đầu.

Ngoài ra hệ thống đo chất lượng câu trả lời và trích dẫn (precision/recall) và
khả năng từ chối khi câu hỏi nằm ngoài ngữ liệu.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

from ..generate.postprocess import is_refusal
from ..text.tokenizer import fold_diacritics

ArticleKey = tuple[str, str]


def article_key(doc_id: str, article_no: str) -> ArticleKey:
    return (doc_id or "", str(article_no or "").strip().lower())


def _dedup(keys: Iterable[ArticleKey]) -> list[ArticleKey]:
    seen: set[ArticleKey] = set()
    out: list[ArticleKey] = []
    for key in keys:
        if key in seen or not key[1]:
            continue
        seen.add(key)
        out.append(key)
    return out


def recall_at_k(ranked: list[ArticleKey], gold: set[ArticleKey], k: int) -> float:
    """Recall nhị phân theo Điều: 1 nếu có ít nhất một Điều đúng trong top-k."""
    if not gold:
        return 0.0
    top = set(_dedup(ranked)[:k])
    return 1.0 if top & gold else 0.0


def full_recall_at_k(ranked: list[ArticleKey], gold: set[ArticleKey], k: int) -> float:
    """Recall đầy đủ: tỷ lệ các Điều đúng được tìm thấy trong top-k."""
    if not gold:
        return 0.0
    top = set(_dedup(ranked)[:k])
    return len(top & gold) / len(gold)


def reciprocal_rank(ranked: list[ArticleKey], gold: set[ArticleKey], k: int) -> float:
    if not gold:
        return 0.0
    for i, key in enumerate(_dedup(ranked)[:k], start=1):
        if key in gold:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: list[ArticleKey], gold: set[ArticleKey], k: int) -> float:
    """nDCG với gain nhị phân và chiết khấu log2 theo vị trí."""
    if not gold:
        return 0.0
    dcg = 0.0
    for i, key in enumerate(_dedup(ranked)[:k], start=1):
        if key in gold:
            dcg += 1.0 / math.log2(i + 1)
    ideal_hits = min(len(gold), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return min(1.0, dcg / idcg) if idcg else 0.0


def hit_at_1(ranked: list[ArticleKey], gold: set[ArticleKey]) -> float:
    deduped = _dedup(ranked)
    return 1.0 if deduped and deduped[0] in gold else 0.0


def _dedup_citations(keys: Iterable[ArticleKey]) -> list[ArticleKey]:
    """Khử trùng trích dẫn theo ``(doc_id, article_no)``, **giữ** cả trích dẫn
    thiếu số Điều (``article_no`` rỗng).

    Khác ``_dedup`` của truy hồi (bỏ key thiếu số Điều): một trích dẫn không
    định danh được Điều vẫn là một trích dẫn câu trả lời đưa ra, nên phải nằm
    trong mẫu số precision và được tính là sai (review #34, R-01). Nhiều trích
    dẫn thiếu số Điều của cùng văn bản gộp thành một.
    """
    seen: set[ArticleKey] = set()
    out: list[ArticleKey] = []
    for key in keys:
        if key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out


def citation_scores(
    citations: list[ArticleKey], gold: set[ArticleKey]
) -> tuple[float, float, float]:
    """Trả về (precision, recall, F1) của trích dẫn, khử trùng theo Điều.

    * precision = số Điều trích dẫn đúng / số trích dẫn duy nhất theo
      ``(doc_id, article_no)``; trích dẫn thiếu số Điều được tính là **sai**;
    * recall    = số Điều vàng được trích dẫn / số Điều vàng.

    Trước #2, recall = 1.0 chỉ cần **một** trích dẫn đúng nên câu cần 2 Điều
    mà chỉ trích 1 Điều vẫn đạt recall tối đa.
    """
    unique = _dedup_citations(citations)
    if not unique or not gold:
        return 0.0, 0.0, 0.0
    correct = {c for c in unique if c in gold}
    precision = len(correct) / len(unique)
    recall = len(correct) / len(gold)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def joint_proxy(hit1: float, citation_precision: float, contains_all: float) -> float:
    """Thước đo **proxy** (không phải "đúng tuyệt đối").

    1 nếu Điều top-1 đúng, ít nhất một nửa trích dẫn đúng và câu trả lời chứa đủ
    thông tin vàng. Vẫn có thể đạt khi thiếu một Điều bắt buộc.
    """
    return 1.0 if hit1 and citation_precision >= 0.5 and contains_all >= 1.0 else 0.0


def joint_strict(
    full_recall: float,
    citation_recall: float,
    n_gold: int,
    contains_all: float,
    claim_support: float | None = None,
) -> float:
    """Thước đo chặt: đủ mọi Điều vàng trong top-k, trích dẫn đủ, chứa đủ thông tin.

    * câu 1 Điều: ``citation_recall >= 0.5``; câu nhiều Điều: ``>= 1.0``;
    * nếu có ``claim_support`` (claim-level guard, #5) thì cần ``>= 0.7``.
    """
    threshold = 0.5 if n_gold <= 1 else 1.0
    ok = full_recall >= 1.0 and citation_recall >= threshold and contains_all >= 1.0
    if claim_support is not None:
        ok = ok and claim_support >= 0.7
    return 1.0 if ok else 0.0


def bootstrap_ci(
    values: list[float],
    *,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 13,
) -> tuple[float, float]:
    """Khoảng tin cậy bootstrap (percentile) cho trung bình; cố định seed để tái lập."""
    import random

    if not values:
        return 0.0, 0.0
    rng = random.Random(seed)
    n = len(values)
    means = sorted(
        sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples)
    )
    lo = means[int((alpha / 2) * (n_resamples - 1))]
    hi = means[int((1 - alpha / 2) * (n_resamples - 1))]
    return round(lo, 4), round(hi, 4)


def normalize_for_match(text: str) -> str:
    text = fold_diacritics((text or "").lower())
    text = text.replace("đ", "d")
    return " ".join(text.split())


def contains_snippets(answer: str, snippets: list[str]) -> tuple[bool, float]:
    """Kiểm tra câu trả lời có chứa các cụm thông tin vàng hay không.

    Trả về ``(đủ tất cả, tỷ lệ cụm xuất hiện)``. So khớp không phân biệt dấu
    để tránh đánh trượt vì khác biệt Unicode.
    """
    if not snippets:
        return True, 1.0
    haystack = normalize_for_match(answer)
    hits = [normalize_for_match(s) for s in snippets]
    found = sum(1 for s in hits if s and s in haystack)
    return found == len(hits), found / len(hits)


@dataclass
class QuestionResult:
    id: str
    question: str
    category: str = ""
    answerable: bool = True
    gold_articles: list[str] = field(default_factory=list)
    doc_id: str = ""
    retrieved: list[dict] = field(default_factory=list)
    citations: list[dict] = field(default_factory=list)
    answer: str = ""
    confidence: float = 0.0
    evidence_sufficient: bool = False
    answer_mode: str = "extractive"
    latency_ms: float = 0.0
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    llm_used: bool = False
    llm_fallback: bool = False
    llm_error: str = ""
    llm_error_type: str = ""
    llm_ms: float = 0.0
    llm_usage: dict[str, int] | None = None
    citation_faithfulness: float | None = None
    claim_support: float | None = None
    claim_guard: str = ""
    expected_behavior: str = ""
    # Hành vi thực tế đọc từ câu trả lời đã trả (answer/refuse/clarify), không suy từ
    # ``evidence_sufficient`` (review #38 R-01).
    observed_behavior: str = ""
    metrics: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "question": self.question,
            "category": self.category,
            "answerable": self.answerable,
            "doc_id": self.doc_id,
            "gold_articles": self.gold_articles,
            "retrieved": self.retrieved,
            "citations": self.citations,
            "answer": self.answer,
            "confidence": round(float(self.confidence), 4),
            "evidence_sufficient": self.evidence_sufficient,
            "answer_mode": self.answer_mode,
            "latency_ms": round(float(self.latency_ms), 2),
            "retrieval_ms": round(float(self.retrieval_ms), 2),
            "generation_ms": round(float(self.generation_ms), 2),
            "llm_used": self.llm_used,
            "llm_fallback": self.llm_fallback,
            "llm_error": self.llm_error,
            "llm_error_type": self.llm_error_type,
            "llm_total_ms": round(float(self.llm_ms), 2),
            "llm_usage": self.llm_usage,
            "citation_faithfulness": self.citation_faithfulness,
            "claim_support": self.claim_support,
            "claim_guard": self.claim_guard,
            "expected_behavior": self.expected_behavior,
            "observed_behavior": self.observed_behavior,
            "metrics": {k: round(float(v), 4) for k, v in self.metrics.items()},
            "warnings": self.warnings,
        }

    @classmethod
    def from_dict(cls, row: dict) -> QuestionResult:
        """Ngược của ``to_dict`` (dùng để chấm lại câu trả lời đã lưu, không chạy lại)."""
        names = {f for f in cls.__dataclass_fields__}
        data = {key: value for key, value in row.items() if key in names}
        data["llm_ms"] = float(row.get("llm_total_ms") or 0.0)
        data["metrics"] = dict(row.get("metrics") or {})
        data["warnings"] = list(row.get("warnings") or [])
        return cls(**data)


ANSWER, REFUSE, CLARIFY = "answer", "refuse", "clarify"


def observed_behavior(answer: str, answer_mode: str = "") -> str:
    """Hành vi **thực tế** của hệ thống, đọc từ câu trả lời đã trả cho người dùng.

    Không suy từ ``evidence_sufficient``: ở chế độ LLM, câu có độ tin cậy dưới ngưỡng vẫn
    có thể là một câu trả lời khẳng định (review #38 R-01, câu ``a07``). Hệ thống chưa có
    chế độ hỏi lại, nên ``clarify`` chỉ khi ``answer_mode == "clarify"``; câu trả lời rỗng
    hoặc là thông báo từ chối (``is_refusal``) là ``refuse``; còn lại là ``answer``.
    """
    if answer_mode == CLARIFY:
        return CLARIFY
    if not (answer or "").strip() or is_refusal(answer):
        return REFUSE
    return ANSWER


def score_behavior(r: QuestionResult) -> QuestionResult:
    """Chấm hành vi của một câu theo câu trả lời thực tế (một nguồn cho runner và chấm lại).

    - ``answer``: hệ thống trả lời (không từ chối/hỏi lại) **và** chứa đủ thông tin vàng;
    - ``refuse``: không khẳng định câu trả lời (từ chối hoặc hỏi lại);
    - ``clarify``: hỏi lại hoặc từ chối; khẳng định một câu trả lời là sai.
    Gán ``observed_behavior``, ``metrics.behavior_correct`` và, với câu không có đáp án,
    ``metrics.refusal_correct``.
    """
    r.observed_behavior = observed_behavior(r.answer, r.answer_mode)
    r.expected_behavior = r.expected_behavior or (ANSWER if r.answerable else REFUSE)
    answered = r.observed_behavior == ANSWER
    if r.expected_behavior == ANSWER:
        ok = answered and r.metrics.get("contains_all", 0.0) >= 1.0
    else:
        ok = not answered
    r.metrics["behavior_correct"] = 1.0 if ok else 0.0
    if not r.answerable:
        r.metrics["refusal_correct"] = 0.0 if answered else 1.0
    return r


def _answered(r: QuestionResult) -> bool:
    return (r.observed_behavior or observed_behavior(r.answer, r.answer_mode)) == ANSWER


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * q))))
    return ordered[idx]


def _expects_refusal(r: QuestionResult) -> bool:
    """Câu dùng để tính độ chính xác từ chối.

    Có ``expected_behavior`` thì chỉ câu ``refuse``; câu ``clarify`` (mơ hồ) không được gộp
    vào refusal accuracy (#3, review #37 R-04). Bộ cũ chưa có trường này: mọi câu
    ``answerable=False`` vẫn tính như trước.
    """
    if r.expected_behavior:
        return r.expected_behavior == "refuse"
    return not r.answerable


def _behavior_block(results: list[QuestionResult]) -> dict:
    out: dict[str, dict] = {}
    for beh in ("answer", "refuse", "clarify"):
        rows = [r for r in results if r.expected_behavior == beh]
        if rows:
            correct = sum(1 for r in rows if r.metrics.get("behavior_correct", 0.0) >= 1.0)
            out[beh] = {"n": len(rows), "correct": correct, "accuracy": round(correct / len(rows), 4)}
    return out


def _claims_block(results: list[QuestionResult]) -> dict:
    rows = [r for r in results if r.claim_support is not None]
    guard: dict[str, int] = {}
    for r in rows:
        guard[r.claim_guard or "unknown"] = guard.get(r.claim_guard or "unknown", 0) + 1
    return {
        "n_llm_outputs": len(rows),
        "citation_faithfulness": round(
            sum(r.citation_faithfulness or 0.0 for r in rows) / len(rows), 4
        ) if rows else None,
        "claim_support": round(sum(r.claim_support or 0.0 for r in rows) / len(rows), 4)
        if rows else None,
        "guard": dict(sorted(guard.items())),
    }


def _by_category(results: list[QuestionResult], k: int) -> dict:
    """Trung bình theo ``category``; refusal_accuracy chỉ tính trên câu phải từ chối."""
    groups: dict[str, list[QuestionResult]] = {}
    for r in results:
        groups.setdefault(r.category or "khác", []).append(r)
    out: dict[str, dict] = {}
    for cat, rows in sorted(groups.items()):
        ans = [r for r in rows if r.answerable]
        una = [r for r in rows if _expects_refusal(r)]
        entry: dict = {"n": len(rows)}
        for key in ("hit@1", f"recall@{k}", "citation_f1", "contains_all", "joint_proxy", "joint_strict"):
            if ans:
                entry[key] = round(sum(r.metrics.get(key, 0.0) for r in ans) / len(ans), 4)
        if una:
            entry["refusal_accuracy"] = round(sum(1 for r in una if not _answered(r)) / len(una), 4)
        out[cat] = entry
    return out


def _answer_rates(results: list[QuestionResult]) -> dict:
    """Tỷ lệ trả lời / từ chối sai trên câu có đáp án, theo hành vi thực tế (#38 R-01)."""
    answerable = [r for r in results if r.answerable]
    answered = sum(1 for r in answerable if _answered(r))
    n = len(answerable)
    return {
        "answer_rate": round(answered / n, 4) if n else 0.0,
        "false_refusal_rate": round((n - answered) / n, 4) if n else 0.0,
        "answer_count": n,
        "false_refusal_count": n - answered,
    }


def _refusal_block(results: list[QuestionResult]) -> dict:
    """Độ chính xác từ chối: câu phải từ chối mà hệ thống **không khẳng định** câu trả lời.

    Chỉ câu ``refuse``; câu clarify có khối ``behavior`` riêng (#37 R-04). Đếm thêm số câu
    hệ thống vẫn trả lời dù ``evidence_sufficient = false`` (minh bạch cho #38 R-01).
    """
    must_refuse = [r for r in results if _expects_refusal(r)]
    correct = sum(1 for r in must_refuse if not _answered(r))
    return {
        "answer_rate": _answer_rates(results)["answer_rate"],
        "n_refuse": len(must_refuse),
        "refusal_accuracy": round(correct / len(must_refuse), 4) if must_refuse else 0.0,
        "correct_refusals": correct,
        "answered_while_insufficient": sum(
            1 for r in results if _answered(r) and not r.evidence_sufficient
        ),
    }


def aggregate(results: list[QuestionResult], k: int = 10) -> dict:
    """Tổng hợp kết quả thành báo cáo JSON có thể ghi ra đĩa."""
    answerable = [r for r in results if r.answerable]
    unanswerable = [r for r in results if not r.answerable]

    def mean(key: str, rows: list[QuestionResult]) -> float:
        vals = [r.metrics.get(key, 0.0) for r in rows]
        return sum(vals) / len(vals) if vals else 0.0

    latencies = [r.latency_ms for r in results]
    retrieval_lat = [r.retrieval_ms for r in results]
    generation_lat = [r.generation_ms for r in results]
    mode_counts: dict[str, int] = {}
    error_counts: dict[str, int] = {}
    type_counts: dict[str, int] = {}
    for r in results:
        mode_counts[r.answer_mode or "unknown"] = mode_counts.get(r.answer_mode or "unknown", 0) + 1
        if r.llm_error:
            kind = r.llm_error.split(":", 1)[0]
            error_counts[kind] = error_counts.get(kind, 0) + 1
        if r.llm_error_type:
            type_counts[r.llm_error_type] = type_counts.get(r.llm_error_type, 0) + 1

    def lat_stats(values: list[float]) -> dict[str, float]:
        return {
            "mean": round(sum(values) / len(values), 2) if values else 0.0,
            "p50": round(percentile(values, 0.50), 2),
            "p95": round(percentile(values, 0.95), 2),
        }

    report = {
        "k": k,
        "n_questions": len(results),
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "retrieval": {
            f"recall@{k}": round(mean(f"recall@{k}", answerable), 4),
            f"full_recall@{k}": round(mean(f"full_recall@{k}", answerable), 4),
            f"mrr@{k}": round(mean(f"mrr@{k}", answerable), 4),
            f"ndcg@{k}": round(mean(f"ndcg@{k}", answerable), 4),
            "hit@1": round(mean("hit@1", answerable), 4),
        },
        "citations": {
            "precision": round(mean("citation_precision", answerable), 4),
            "recall": round(mean("citation_recall", answerable), 4),
            "f1": round(mean("citation_f1", answerable), 4),
        },
        "answers": {
            "contains_rate": round(mean("contains_rate", answerable), 4),
            "all_rate": round(mean("contains_all", answerable), 4),
            **_answer_rates(results),
        },
        # joint_proxy KHÔNG phải "đúng tuyệt đối" (xem docstring); joint_strict
        # đòi đủ mọi Điều vàng + trích dẫn đủ + chứa đủ thông tin (#2).
        "joint": {
            "joint_proxy": round(mean("joint_proxy", answerable), 4),
            "joint_strict": round(mean("joint_strict", answerable), 4),
        },
        "ci95": {
            name: list(bootstrap_ci([r.metrics.get(key, 0.0) for r in answerable]))
            for name, key in (
                (f"recall@{k}", f"recall@{k}"),
                (f"mrr@{k}", f"mrr@{k}"),
                ("hit@1", "hit@1"),
                ("citation_f1", "citation_f1"),
                ("joint_proxy", "joint_proxy"),
                ("joint_strict", "joint_strict"),
            )
        },
        "by_category": _by_category(results, k),
        "refusal": _refusal_block(results),
        "latency_ms": {
            **lat_stats(latencies),
            # Tách truy hồi / sinh câu trả lời (gồm LLM nếu có) để không nhầm
            # độ trễ LLM với độ trễ truy hồi.
            "retrieval": lat_stats(retrieval_lat),
            "generation": lat_stats(generation_lat),
        },
        "generation": {
            "mode_counts": dict(sorted(mode_counts.items())),
            # Chế độ **thực tế** suy từ từng câu, khác ``settings.mode`` (chế độ
            # cấu hình): run cấu hình LLM mà mọi câu đều fallback thì vẫn là
            # "extractive" ở đây (#33 R-03).
            "mode_effective": _effective_mode(results),
            "llm_used": sum(1 for r in results if r.llm_used),
            "llm_fallback": sum(1 for r in results if r.llm_fallback),
            "llm_errors": dict(sorted(error_counts.items())),
            # Tên theo #4 (W1-C4): số câu fallback, lỗi theo loại, thời gian LLM.
            "llm_fallback_count": sum(1 for r in results if r.llm_fallback),
            "llm_error_type": dict(sorted(type_counts.items())),
            "llm_total_ms": lat_stats([r.llm_ms for r in results if r.llm_ms > 0]),
            # #6: token đo được từ ``usage`` của nhà cung cấp (kể cả câu bị guard loại).
            "llm_tokens": _token_block(results),
        },
        # #5: chỉ tính trên câu có đầu ra LLM (kể cả câu bị guard loại).
        "claims": _claims_block(results),
        # #3: answer / refuse / clarify báo cáo riêng, không gộp thành một số.
        "behavior": _behavior_block(results),
        "per_question": [r.to_dict() for r in results],
    }
    return report


def _token_block(results: list[QuestionResult]) -> dict:
    """Tổng/trung bình token LLM trên các lần gọi có ``usage`` (#6, chi phí ước tính)."""
    calls = [r.llm_usage for r in results if isinstance(r.llm_usage, dict)]
    prompt = sum(int(u.get("prompt_tokens", 0)) for u in calls)
    completion = sum(int(u.get("completion_tokens", 0)) for u in calls)
    n = len(calls)
    return {
        "n_calls": n,
        # Câu đã gọi LLM (có llm_ms) mà không có usage: chi phí của chúng không đo được.
        "n_calls_without_usage": sum(
            1 for r in results if r.llm_ms > 0 and not isinstance(r.llm_usage, dict)
        ),
        "prompt_total": prompt,
        "completion_total": completion,
        "prompt_mean": round(prompt / n, 1) if n else 0.0,
        "completion_mean": round(completion / n, 1) if n else 0.0,
    }


def _effective_mode(results: list[QuestionResult]) -> str:
    """``extractive`` | ``llm`` | ``mixed`` | ``none`` theo số câu thực sự do LLM sinh."""
    if not results:
        return "none"
    used = sum(1 for r in results if r.llm_used)
    if used == 0:
        return "extractive"
    return "llm" if used == len(results) else "mixed"


def _run_header(report: dict) -> list[str]:
    """Khối "Cấu hình chạy" để mọi con số truy được về đúng lần chạy."""
    settings = report.get("settings") or {}
    dataset = report.get("dataset") or {}
    index = report.get("index") or {}
    git = report.get("git") or {}
    gen = report.get("generation") or {}
    warmup = report.get("warmup", "")
    if report.get("warmup_requested") not in (None, warmup):
        warmup = f"{warmup} (yêu cầu {report['warmup_requested']})"
    rows = [
        ("Thời điểm chạy (UTC)", report.get("generated_at", "")),
        ("Git commit", git.get("commit") or report.get("git_commit", "")),
        ("Trạng thái git", git.get("state", "")),
        ("Bộ câu hỏi", dataset.get("path", "")),
        ("sha256 bộ câu hỏi", (dataset.get("sha256") or "")[:16]),
        ("Chế độ trả lời (cấu hình)", settings.get("mode", "")),
        ("Chế độ trả lời (thực tế)", gen.get("mode_effective", "")),
        ("Phương thức truy hồi", settings.get("method", "")),
        ("Embedder (cấu hình)", settings.get("embedder", "")),
        ("Embedder (chỉ mục đã nạp)", index.get("embedder", "")),
        ("Reranker", settings.get("reranker", "")),
        ("LLM provider / model", settings.get("llm", "")),
        ("Warmup (câu đã chạy, không tính điểm)", warmup),
        ("sha256 manifest chỉ mục", (report.get("index_manifest_hash") or "")[:16]),
        ("Số chunk trong chỉ mục", index.get("n_chunks", index.get("chunks", ""))),
    ]
    rows = [(k, v) for k, v in rows if v not in ("", None)]
    if not rows:
        return []
    out = ["## Cấu hình chạy", "", "| Mục | Giá trị |", "|---|---|"]
    out += [f"| {k} | `{v}` |" for k, v in rows]
    out.append("")
    warnings = report.get("provenance_warnings") or []
    if warnings:
        out += ["**Cảnh báo provenance:**", ""]
        out += [f"- {w}" for w in warnings]
        out.append("")
    return out


def to_markdown(report: dict) -> str:
    """Sinh bảng Markdown ngắn gọn từ báo cáo tổng hợp."""
    k = report["k"]
    ret = report["retrieval"]
    cit = report["citations"]
    ans = report["answers"]
    ref = report["refusal"]
    lat = report["latency_ms"]
    lines = [
        "# Kết quả đánh giá Legal-RAG",
        "",
        f"- Số câu hỏi: **{report['n_questions']}** "
        f"({report['n_answerable']} trả lời được, {report['n_unanswerable']} ngoài miền)",
        f"- Chỉ mục: top-k = **{k}**",
        *(
            [
                "- **Không có câu trả lời được**: các thước đo truy hồi, trích dẫn, "
                "joint và CI bên dưới là N/A (ghi 0 chỉ vì không có mẫu)."
            ]
            if not report.get("n_answerable")
            else []
        ),
        "",
    ]
    lines.extend(_run_header(report))
    lines += [
        "## Truy hồi",
        "",
        "| Thước đo | Giá trị |",
        "|---|---:|",
        f"| Recall@{k} | {ret[f'recall@{k}']:.4f} |",
        f"| Full recall@{k} | {ret[f'full_recall@{k}']:.4f} |",
        f"| MRR@{k} | {ret[f'mrr@{k}']:.4f} |",
        f"| nDCG@{k} | {ret[f'ndcg@{k}']:.4f} |",
        f"| Hit@1 | {ret['hit@1']:.4f} |",
        "",
        "## Trích dẫn và câu trả lời",
        "",
        "| Thước đo | Giá trị |",
        "|---|---:|",
        f"| Citation precision | {cit['precision']:.4f} |",
        f"| Citation recall | {cit['recall']:.4f} |",
        f"| Citation F1 | {cit['f1']:.4f} |",
        f"| Tỷ lệ chứa thông tin vàng | {ans['contains_rate']:.4f} |",
        f"| Tỷ lệ chứa đủ thông tin vàng | {ans['all_rate']:.4f} |",
        f"| Tỷ lệ trả lời câu hỏi có đáp án | {ans['answer_rate']:.4f} |",
        f"| Tỷ lệ từ chối sai trên câu có đáp án | {ans['false_refusal_rate']:.4f} |",
    ]
    joint = report.get("joint")
    if joint:
        lines += [
            f"| joint_proxy (proxy, **không** phải đúng tuyệt đối) | {joint['joint_proxy']:.4f} |",
            f"| joint_strict (đủ Điều vàng + trích dẫn đủ + đủ thông tin) | {joint['joint_strict']:.4f} |",
        ]
    ci = report.get("ci95")
    if ci:
        lines += [
            "",
            "## Khoảng tin cậy 95% (bootstrap 1.000 lần, câu có đáp án)",
            "",
            "| Thước đo | Giá trị | CI 95% |",
            "|---|---:|---|",
        ]
        point = {
            f"recall@{k}": ret.get(f"recall@{k}"),
            f"mrr@{k}": ret.get(f"mrr@{k}"),
            "hit@1": ret.get("hit@1"),
            "citation_f1": cit.get("f1"),
            "joint_proxy": (joint or {}).get("joint_proxy"),
            "joint_strict": (joint or {}).get("joint_strict"),
        }
        for name, (lo, hi) in ci.items():
            val = point.get(name)
            shown = f"{val:.4f}" if isinstance(val, (int, float)) else "—"
            lines.append(f"| {name} | {shown} | [{lo:.4f}, {hi:.4f}] |")
    cats = report.get("by_category")
    if cats:
        lines += [
            "",
            "## Theo nhóm câu hỏi",
            "",
            "| Nhóm | n | Hit@1 | Citation F1 | joint_strict | Từ chối đúng |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for cat, e in cats.items():
            def f(key):
                return f"{e[key]:.2f}" if key in e else "—"
            lines.append(
                f"| {cat} | {e['n']} | {f('hit@1')} | {f('citation_f1')} | "
                f"{f('joint_strict')} | {f('refusal_accuracy')} |"
            )
    lines += [
        "",
        "## Từ chối và độ trễ",
        "",
        "| Thước đo | Giá trị |",
        "|---|---:|",
        f"| Tỷ lệ trả lời câu hỏi có đáp án | {ref['answer_rate']:.4f} |",
        f"| Độ chính xác từ chối (câu phải từ chối, không gồm câu mơ hồ) | {ref['refusal_accuracy']:.4f} |",
        f"| Số câu ngoài miền từ chối đúng | {ref['correct_refusals']} |",
        (f"| Câu vẫn trả lời dù `evidence_sufficient = false` (tính là trả lời) | "
         f"{ref.get('answered_while_insufficient', 0)} |"),
        f"| Độ trễ trung bình (ms) | {lat['mean']:.1f} |",
        f"| Độ trễ p50 / p95 (ms) | {lat['p50']:.1f} / {lat['p95']:.1f} |",
    ]
    for part, label in (("retrieval", "truy hồi"), ("generation", "sinh câu trả lời")):
        if isinstance(lat.get(part), dict):
            sub = lat[part]
            lines.append(
                f"| Độ trễ {label} trung bình / p50 / p95 (ms) | "
                f"{sub['mean']:.1f} / {sub['p50']:.1f} / {sub['p95']:.1f} |"
            )
    gen = report.get("generation")
    if gen:
        modes = ", ".join(f"{m}: {n}" for m, n in gen.get("mode_counts", {}).items()) or "—"
        errors = ", ".join(f"{e}: {n}" for e, n in gen.get("llm_errors", {}).items()) or "không có"
        lines += [
            "",
            "## Chế độ sinh câu trả lời",
            "",
            "| Thước đo | Giá trị |",
            "|---|---|",
            f"| Số câu theo chế độ | {modes} |",
            f"| Số câu LLM thực sự trả lời | {gen.get('llm_used', 0)} |",
            f"| Số câu LLM lỗi → fallback extractive | {gen.get('llm_fallback', 0)} |",
            f"| Lỗi LLM theo loại | {errors} |",
        ]
        llm_lat = gen.get("llm_total_ms") or {}
        if llm_lat.get("mean"):
            lines.append(
                f"| Thời gian LLM trung bình / p95 (ms, gồm thử lại) | "
                f"{llm_lat['mean']:.1f} / {llm_lat['p95']:.1f} |"
            )
    beh = report.get("behavior") or {}
    if beh:
        labels = {
            "answer": "Trả lời đúng (có căn cứ + chứa đủ thông tin vàng)",
            "refuse": "Từ chối đúng",
            "clarify": "Không khẳng định khi câu hỏi mơ hồ (hỏi lại hoặc từ chối)",
        }
        lines += [
            "",
            "## Theo hành vi mong đợi (báo cáo riêng, không gộp)",
            "",
            "| Hành vi mong đợi | n | Đúng | Tỷ lệ |",
            "|---|---:|---:|---:|",
        ]
        for name, e in beh.items():
            lines.append(f"| {labels.get(name, name)} | {e['n']} | {e['correct']} | {e['accuracy']:.4f} |")
    claims = report.get("claims") or {}
    if claims.get("n_llm_outputs"):
        guard = ", ".join(f"{g}: {n}" for g, n in claims.get("guard", {}).items()) or "—"
        lines += [
            "",
            "## Kiểm chứng claim của LLM (#5)",
            "",
            "| Thước đo | Giá trị |",
            "|---|---|",
            f"| Số câu có đầu ra LLM | {claims['n_llm_outputs']} |",
            f"| citation_faithfulness (marker hợp lệ / tổng marker) | {claims['citation_faithfulness']:.4f} |",
            f"| claim_support (claim có căn cứ / claim có citation) | {claims['claim_support']:.4f} |",
            f"| Trạng thái guard | {guard} |",
        ]
    lines += [
        "",
        "## Chi tiết theo câu hỏi",
        "",
        f"| ID | Loại | Đúng Điều@1 | Recall@{k} | MRR | Trích dẫn P | Đủ tin cậy | Hành vi (mong đợi → thực tế) |",
        "|---|---|:---:|---:|---:|---:|:---:|---|",
    ]
    for row in report["per_question"]:
        m = row["metrics"]
        mark = "—" if not row["answerable"] else ("✓" if m.get("hit@1") else "✗")
        lines.append(
            f"| {row['id']} | {row['category']} | {mark} | "
            f"{m.get(f'recall@{k}', 0):.2f} | {m.get(f'mrr@{k}', 0):.2f} | "
            f"{m.get('citation_precision', 0):.2f} | "
            f"{'✓' if row['evidence_sufficient'] else '✗'} | "
            f"{row.get('expected_behavior') or '—'} → {row.get('observed_behavior') or '—'} |"
        )
    return "\n".join(lines) + "\n"
