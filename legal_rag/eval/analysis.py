"""Phân loại lỗi cho báo cáo cuối (W1-C6, #6).

Taxonomy theo issue #6: miss retrieval, sai Điều, thiếu Khoản, citation sai,
claim không được hỗ trợ, refusal sai, clarify sai, generation sai. Mỗi câu chỉ
nhận **một** nhãn: nhãn của lỗi xảy ra sớm nhất trong pipeline.
"""

from __future__ import annotations

from .metrics import ANSWER, observed_behavior

MISS_RETRIEVAL = "miss retrieval"
WRONG_ARTICLE = "sai Điều"
MISSING_CLAUSE = "thiếu Khoản/ý"
WRONG_CITATION = "citation sai"
UNSUPPORTED_CLAIM = "claim không được hỗ trợ"
WRONG_REFUSAL_ANSWERABLE = "refusal sai (từ chối câu trả lời được)"
WRONG_ANSWER_UNANSWERABLE = "refusal sai (trả lời câu phải từ chối)"
WRONG_CLARIFY = "clarify sai"
GENERATION = "generation sai"

# Thứ tự ưu tiên khi chọn top lỗi: bịa câu trả lời cho câu ngoài miền là nặng nhất.
SEVERITY = [
    WRONG_ANSWER_UNANSWERABLE,
    WRONG_ARTICLE,
    MISS_RETRIEVAL,
    UNSUPPORTED_CLAIM,
    WRONG_CITATION,
    MISSING_CLAUSE,
    GENERATION,
    WRONG_REFUSAL_ANSWERABLE,
    WRONG_CLARIFY,
]


def classify(row: dict, k: int = 10) -> str | None:
    """Nhãn lỗi của một câu trong ``per_question`` (None = đúng)."""
    m = row.get("metrics") or {}
    behavior = row.get("expected_behavior") or ("answer" if row.get("answerable", True) else "refuse")
    # Hành vi thực tế từ câu trả lời đã trả, cùng tiêu chí với runner/aggregate (#38 R-01);
    # artifact cũ chưa có trường này thì tính lại từ answer + answer_mode.
    observed = row.get("observed_behavior") or observed_behavior(
        row.get("answer") or "", row.get("answer_mode") or ""
    )
    answered = observed == ANSWER
    if behavior == "refuse":
        return WRONG_ANSWER_UNANSWERABLE if answered else None
    if behavior == "clarify":
        return WRONG_CLARIFY if answered else None
    if m.get(f"recall@{k}", 0.0) <= 0.0:
        return MISS_RETRIEVAL
    if not answered:
        return WRONG_REFUSAL_ANSWERABLE
    if m.get("hit@1", 0.0) <= 0.0:
        return WRONG_ARTICLE
    claim = row.get("claim_support")
    if row.get("llm_used") and claim is not None and claim < 0.7:
        return UNSUPPORTED_CLAIM
    if m.get("citation_precision", 0.0) < 1.0 or m.get("citation_recall", 0.0) < 1.0:
        return WRONG_CITATION
    if m.get("contains_all", 0.0) < 1.0:
        return MISSING_CLAUSE if m.get("contains_rate", 0.0) > 0.0 else GENERATION
    return None


def error_table(rows: list[tuple[str, dict]], k: int = 10, top: int = 10) -> dict:
    """``rows`` = [(tên bộ, per_question row)] → đếm theo nhãn + top lỗi theo mức nặng."""
    counts: dict[str, int] = {}
    errors = []
    for set_name, row in rows:
        label = classify(row, k)
        if label is None:
            continue
        counts[label] = counts.get(label, 0) + 1
        errors.append(
            {
                "set": set_name,
                "id": row.get("id"),
                "question": row.get("question", ""),
                "label": label,
                "gold": row.get("gold_articles", []),
                "top_retrieved": [r.get("article_no") for r in (row.get("retrieved") or [])[:3]],
                "cited": [c.get("article_no") for c in (row.get("citations") or [])],
                "answer": (row.get("answer") or "")[:240],
            }
        )
    rank = {label: i for i, label in enumerate(SEVERITY)}
    errors.sort(key=lambda e: (rank.get(e["label"], len(SEVERITY)), e["set"], str(e["id"])))
    ordered = {lab: counts[lab] for lab in SEVERITY if lab in counts}
    return {"counts": ordered, "n_errors": len(errors), "top": errors[:top]}
