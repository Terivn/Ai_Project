"""Hậu xử lý trích dẫn và kiểm tra tính hợp lệ của câu trả lời."""

from __future__ import annotations

import re

from ..types import Citation

_MARKER = re.compile(r"\[\s*S?\s*(\d+(?:\s*[,;]\s*S?\s*\d+)*)\s*\]")
_GROUP = re.compile(r"\[([^\]]+)\]")


def rewrite_citation_markers(
    text: str, source_citations: list[Citation]
) -> tuple[str, list[Citation], list[str]]:
    """Đổi ``[S1]`` (theo ngữ liệu) thành ``[1]`` (theo thứ tự xuất hiện).

    Trả về (text mới, citations đã sắp theo thứ tự, warnings).
    """
    warnings: list[str] = []
    by_source = {c.index: c for c in source_citations}
    order: list[int] = []
    invalid: set[int] = set()

    def repl_group(match: re.Match[str]) -> str:
        raw = match.group(1)
        nums = [int(x) for x in re.findall(r"\d+", raw)]
        valid: list[int] = []
        for n in nums:
            if n in by_source:
                if n not in order:
                    order.append(n)
                valid.append(order.index(n) + 1)
            else:
                invalid.add(n)
        if not valid:
            return ""
        return "[" + ", ".join(str(v) for v in valid) + "]"

    new_text = _GROUP.sub(lambda m: repl_group(m) if _MARKER.fullmatch(m.group(0)) else m.group(0), text)
    # Dọn khoảng trắng thừa trước dấu câu sau khi bỏ marker hỏng.
    new_text = re.sub(r"\s+([,.;:])", r"\1", new_text)
    new_text = re.sub(r"[ \t]{2,}", " ", new_text)
    if invalid:
        warnings.append(
            f"Đã bỏ {len(invalid)} trích dẫn không tồn tại trong ngữ liệu."
        )
    if not order:
        warnings.append("Câu trả lời không chứa trích dẫn nguồn hợp lệ.")

    citations: list[Citation] = []
    for i, src_idx in enumerate(order, start=1):
        c = by_source[src_idx]
        citations.append(
            Citation(
                index=i,
                chunk_id=c.chunk_id,
                doc_title=c.doc_title,
                doc_id=c.doc_id,
                doc_number=c.doc_number,
                article_no=c.article_no,
                article_title=c.article_title,
                chapter=c.chapter,
                quote=c.quote,
                source_url=c.source_url,
            )
        )
    return new_text.strip(), citations, warnings


def cited_sources(text: str, source_citations: list[Citation]) -> list[Citation]:
    """Trả về các citation được nhắc tới trong ``text`` (dạng [S…] hoặc [n])."""
    nums = set()
    for m in _MARKER.finditer(text):
        nums.update(int(x) for x in re.findall(r"\d+", m.group(1)))
    if any(c.index in nums for c in source_citations):
        return [c for c in source_citations if c.index in nums]
    return [c for c in source_citations if c.index in nums]


def is_refusal(text: str) -> bool:
    low = (text or "").lower()
    return any(
        phrase in low
        for phrase in (
            "không tìm thấy đủ căn cứ",
            "không đủ căn cứ",
            "không tìm thấy thông tin",
            "không có thông tin trong ngữ liệu",
        )
    )
