"""Kiểm tra bộ câu hỏi đánh giá: schema, Điều vàng, snippet kiểm chứng, trùng lặp (#3, #10).

Dùng chung cho ``scripts/verify_eval_sets.py`` (W1-C3) và
``scripts/verify_demo_questions.py`` (W1-B4).
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from .metrics import normalize_for_match

REQUIRED_FIELDS = (
    "id",
    "question",
    "answerable",
    "category",
    "reason",
    "expected_behavior",
    "doc_id",
    "gold_articles",
    "answer_contains",
)
BEHAVIORS = {"answer", "refuse", "clarify"}


def load_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as fh:
        for n, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:  # pragma: no cover - báo lỗi rõ dòng
                raise ValueError(f"{path}:{n}: JSON lỗi: {exc}") from exc
    return rows


def validate_schema(
    rows: list[dict],
    *,
    required: Iterable[str] = REQUIRED_FIELDS,
    answerable: bool | None = None,
    behavior: str | None = None,
) -> list[str]:
    """Trả về danh sách lỗi schema (rỗng = hợp lệ)."""
    errors: list[str] = []
    seen: set[str] = set()
    for i, row in enumerate(rows, start=1):
        rid = str(row.get("id") or f"dòng {i}")
        for f in required:
            if f not in row:
                errors.append(f"{rid}: thiếu trường '{f}'")
        if rid in seen:
            errors.append(f"{rid}: trùng id")
        seen.add(rid)
        if not str(row.get("question", "")).strip():
            errors.append(f"{rid}: câu hỏi rỗng")
        beh = row.get("expected_behavior")
        if beh is not None and beh not in BEHAVIORS:
            errors.append(f"{rid}: expected_behavior '{beh}' không hợp lệ")
        if answerable is not None and bool(row.get("answerable")) != answerable:
            errors.append(f"{rid}: answerable phải là {answerable}")
        if behavior is not None and beh != behavior:
            errors.append(f"{rid}: expected_behavior phải là '{behavior}'")
        if row.get("answerable"):
            if not row.get("doc_id") or not row.get("gold_articles"):
                errors.append(f"{rid}: câu trả lời được phải có doc_id và gold_articles")
            if not row.get("answer_contains"):
                errors.append(f"{rid}: câu trả lời được phải có answer_contains")
    return errors


def article_texts(chunks_path: str | Path) -> dict[tuple[str, str], str]:
    """Ghép text các chunk theo ``(doc_id, article_no)`` từ ``chunks.jsonl``."""
    parts: dict[tuple[str, str], list[tuple[int, str]]] = defaultdict(list)
    with Path(chunks_path).open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            c = json.loads(line)
            key = (c.get("doc_id", ""), str(c.get("article_no", "")).strip().lower())
            parts[key].append((int(c.get("order", 0) or 0), c.get("raw_text") or c.get("text") or ""))
    return {k: "\n".join(t for _, t in sorted(v)) for k, v in parts.items()}


def verify_gold(rows: list[dict], articles: dict[tuple[str, str], str]) -> list[str]:
    """Điều vàng phải tồn tại; mọi ``answer_contains`` phải có trong text các Điều vàng."""
    errors: list[str] = []
    for row in rows:
        if not row.get("answerable"):
            continue
        rid, doc = row["id"], row.get("doc_id", "")
        texts = []
        for art in row.get("gold_articles") or []:
            key = (doc, str(art).strip().lower())
            if key not in articles:
                errors.append(f"{rid}: Điều {art} của {doc} không có trong corpus")
            else:
                texts.append(articles[key])
        hay = normalize_for_match("\n".join(texts))
        for snip in row.get("answer_contains") or []:
            if texts and normalize_for_match(snip) not in hay:
                errors.append(f"{rid}: '{snip}' không có trong text Điều vàng")
    return errors


def _lower_nfc(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text or "").lower().split())


def check_absent(rows: list[dict], corpus_text: str) -> list[str]:
    """Câu ngoài miền có ``check_absent``: các cụm đó không được xuất hiện trong corpus.

    So khớp **giữ dấu** (chỉ chuẩn hoá NFC + chữ thường): bỏ dấu sẽ làm
    "đèn đỏ" trùng "đến đó" và báo nhầm.
    """
    hay = _lower_nfc(corpus_text)
    errors = []
    for row in rows:
        for term in row.get("check_absent") or []:
            if _lower_nfc(term) in hay:
                errors.append(f"{row['id']}: cụm '{term}' lại có trong corpus — câu có thể trả lời được")
    return errors


def _grams(text: str, n: int = 3) -> set[str]:
    t = re.sub(r"[^\w ]", " ", normalize_for_match(text))
    t = " ".join(t.split())
    return {t[i : i + n] for i in range(max(0, len(t) - n + 1))}


def similarity(a: str, b: str) -> float:
    """Jaccard trên 3-gram ký tự sau khi bỏ dấu, chữ thường."""
    ga, gb = _grams(a), _grams(b)
    return len(ga & gb) / len(ga | gb) if ga and gb else 0.0


def near_duplicates(
    rows: list[dict], reference: list[dict], *, threshold: float = 0.6
) -> list[tuple[str, str, float]]:
    """Cặp (id, id tham chiếu, độ giống) có câu trùng/chứa nhau hoặc giống >= ngưỡng."""
    out = []
    for r in rows:
        qa = normalize_for_match(r.get("question", ""))
        for ref in reference:
            qb = normalize_for_match(ref.get("question", ""))
            sim = similarity(qa, qb)
            if qa == qb or (min(len(qa), len(qb)) > 15 and (qa in qb or qb in qa)) or sim >= threshold:
                out.append((str(r.get("id")), str(ref.get("id")), round(sim, 3)))
    return out
