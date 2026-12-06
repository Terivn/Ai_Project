"""Chấm lại hành vi answer/refuse/clarify của ``results.json`` đã lưu (#38 R-01).

Dùng khi tiêu chí chấm hành vi đổi mà câu trả lời đã sinh không đổi: đọc lại
``per_question`` (câu trả lời, chế độ, metric đã đo), chấm bằng **cùng** hàm
``score_behavior`` với runner, rồi chỉ thay các khối phụ thuộc hành vi. Truy hồi,
trích dẫn, joint, CI, độ trễ, token và câu trả lời giữ nguyên byte-đối-byte về giá trị;
không chạy lại truy hồi hay LLM.
"""

from __future__ import annotations

import copy

from .metrics import (
    QuestionResult,
    _answer_rates,
    _behavior_block,
    _by_category,
    _refusal_block,
    score_behavior,
)

RESCORE_REASON = (
    "Chấm lại hành vi answer/refuse/clarify theo câu trả lời thực tế thay vì "
    "evidence_sufficient (review #38 R-01); không chạy lại truy hồi/sinh"
)


def _behavior_view(row: dict) -> tuple:
    m = row.get("metrics") or {}
    return m.get("behavior_correct"), m.get("refusal_correct")


def rescore_report(report: dict, *, provenance: dict | None = None) -> tuple[dict, list[str]]:
    """Trả (báo cáo đã chấm lại, id các câu đổi kết quả hành vi).

    Chỉ đổi: ``per_question[*].observed_behavior``, ``metrics.behavior_correct`` /
    ``refusal_correct``, khối ``behavior``, ``refusal``, các tỷ lệ trả lời trong
    ``answers`` và ``refusal_accuracy`` trong ``by_category``; ghi ``rescored``.
    """
    k = int(report.get("k", 10))
    old_rows = report.get("per_question") or []
    results = [score_behavior(QuestionResult.from_dict(row)) for row in old_rows]
    new = copy.deepcopy(report)
    new_rows = [r.to_dict() for r in results]
    changed = [
        new_row["id"]
        for old_row, new_row in zip(old_rows, new_rows, strict=True)
        if _behavior_view(old_row) != _behavior_view(new_row)
    ]
    new["per_question"] = new_rows
    new.setdefault("answers", {}).update(_answer_rates(results))
    new["refusal"] = _refusal_block(results)
    new["behavior"] = _behavior_block(results)
    categories = _by_category(results, k)
    for cat, entry in (new.get("by_category") or {}).items():
        fresh = categories.get(cat) or {}
        if "refusal_accuracy" in fresh:
            entry["refusal_accuracy"] = fresh["refusal_accuracy"]
    new["rescored"] = {**(provenance or {}), "reason": RESCORE_REASON, "changed_ids": changed}
    return new, changed
