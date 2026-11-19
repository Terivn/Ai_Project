"""Trích xuất metadata của văn bản: số hiệu, loại, cơ quan, ngày ban hành."""

from __future__ import annotations

import re
from datetime import date

from ..types import LegalDocument

_DOC_NUMBER = re.compile(
    r"(?:Số|Luật số|Nghị định số|Thông tư số|Quyết định số)\s*[:\-]?\s*"
    r"(\d{1,4}[A-Za-zĐ\-/0-9]*?(?:/[A-ZĐ\-]+)?)",
    re.IGNORECASE,
)
_NUMBER_CORE = re.compile(r"\b(\d{1,4}/\d{4}/[A-ZĐ][A-ZĐ\-]*|\d{1,4}/[A-ZĐ][A-ZĐ\-]*)\b")
_DATE_VN = re.compile(
    r"ngày\s+(\d{1,2})\s+tháng\s+(\d{1,2})\s+năm\s+(\d{4})", re.IGNORECASE
)
_EFFECTIVE = re.compile(
    r"(?:có hiệu lực|hiệu lực thi hành)[^.;\n]{0,60}?"
    r"(?:từ\s+)?ngày\s+(\d{1,2})\s+tháng\s+(\d{1,2})\s+năm\s+(\d{4})",
    re.IGNORECASE,
)

_DOC_TYPES = [
    ("BỘ LUẬT", "Bộ luật"),
    ("LUẬT", "Luật"),
    ("NGHỊ ĐỊNH", "Nghị định"),
    ("THÔNG TƯ LIÊN TỊCH", "Thông tư liên tịch"),
    ("THÔNG TƯ", "Thông tư"),
    ("QUYẾT ĐỊNH", "Quyết định"),
    ("NGHỊ QUYẾT", "Nghị quyết"),
    ("PHÁP LỆNH", "Pháp lệnh"),
    ("CHỈ THỊ", "Chỉ thị"),
    ("CÔNG VĂN", "Công văn"),
]

_ISSUERS = [
    ("QUỐC HỘI", "Quốc hội"),
    ("ỦY BAN THƯỜNG VỤ QUỐC HỘI", "Ủy ban Thường vụ Quốc hội"),
    ("CHÍNH PHỦ", "Chính phủ"),
    ("THỦ TƯỚNG CHÍNH PHỦ", "Thủ tướng Chính phủ"),
    ("TÒA ÁN NHÂN DÂN TỐI CAO", "Tòa án nhân dân tối cao"),
    ("HỘI ĐỒNG THẨM PHÁN", "Hội đồng Thẩm phán Tòa án nhân dân tối cao"),
    ("BỘ ", "Bộ"),
    ("ỦY BAN NHÂN DÂN", "Ủy ban nhân dân"),
    ("HỘI ĐỒNG NHÂN DÂN", "Hội đồng nhân dân"),
]


def _iso_date(match: re.Match[str] | None) -> str:
    if not match:
        return ""
    try:
        return date(int(match.group(3)), int(match.group(2)), int(match.group(1))).isoformat()
    except ValueError:
        return ""


def detect_doc_type(text: str) -> str:
    head = text[:1500].upper()
    for needle, label in _DOC_TYPES:
        if re.search(rf"\b{re.escape(needle)}\b", head):
            return label
    return ""


def detect_issuer(text: str) -> str:
    head = text[:1500]
    for needle, label in _ISSUERS:
        if needle in head.upper():
            return label.strip()
    return ""


def detect_doc_number(text: str, title: str = "") -> str:
    head = text[:3000]
    m = _DOC_NUMBER.search(head)
    if m:
        cand = m.group(1).strip(" .,;:")
        if len(cand) >= 3:
            return cand
    m2 = _NUMBER_CORE.search(title) or _NUMBER_CORE.search(head)
    return m2.group(1) if m2 else ""


def detect_dates(text: str, title: str = "") -> tuple[str, str]:
    """Trả về (ngày ban hành, ngày có hiệu lực) dạng ISO nếu tìm thấy."""
    head = text[:4000]
    issue = _iso_date(_DATE_VN.search(title)) or _iso_date(_DATE_VN.search(head))
    m_eff = _EFFECTIVE.search(head)
    effective = _iso_date(m_eff) if m_eff else ""
    return issue, effective


def make_doc_id(doc_number: str, title: str, fallback: str) -> str:
    base = doc_number or title or fallback
    slug = re.sub(r"[^a-z0-9]+", "-", base.lower()).strip("-")
    return (slug or fallback)[:90]


def extract_metadata(
    text: str,
    *,
    fallback_title: str = "",
    source_url: str = "",
    extra: dict | None = None,
) -> LegalDocument:
    title = (fallback_title or "").strip()
    if not title:
        for line in text.split("\n")[:30]:
            s = line.strip()
            if len(s) > 12 and s.upper() == s and any(c.isalpha() for c in s):
                title = s.title()
                break
    doc_type = detect_doc_type(text)
    doc_number = detect_doc_number(text, title)
    issue, effective = detect_dates(text, title)
    doc_id = make_doc_id(doc_number, title, fallback="doc")
    return LegalDocument(
        doc_id=doc_id,
        title=title or doc_id,
        doc_number=doc_number,
        doc_type=doc_type,
        issuer=detect_issuer(text),
        issue_date=issue,
        effective_date=effective,
        source_url=source_url,
        text=text,
        metadata=extra or {},
    )
