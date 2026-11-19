"""Phân tích cấu trúc văn bản quy phạm pháp luật Việt Nam.

Văn bản luật có cấu trúc phân cấp: Phần → Chương → Mục → Điều → Khoản → Điểm.
Module này nhận diện cấp Chương/Mục/Điều; cấp Khoản/Điểm được xử lý khi
chunking để giữ được ngữ cảnh điều luật.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

CHAPTER_RE = re.compile(r"^\s*Ch(?:ư|u)ơng\s+([IVXLCDM]+|\d+)\s*[\.\-:]?\s*(.*)$", re.IGNORECASE)
SECTION_RE = re.compile(r"^\s*M(?:ụ|u)c\s+(\d+[a-z]?)\s*[\.\-:]?\s*(.*)$", re.IGNORECASE)
ARTICLE_RE = re.compile(r"^\s*(?:Điều|Ðiều)\s+(\d+[a-z]?)\s*[\.\-:]?\s*(.*)$", re.IGNORECASE)
PART_RE = re.compile(r"^\s*Ph(?:ầ|â)n\s+([IVXLCDM]+|\d+)\s*[\.\-:]?\s*(.*)$", re.IGNORECASE)
APPENDIX_RE = re.compile(r"^\s*(Phụ\s*lục)\b.*$", re.IGNORECASE)

# Dòng mục lục: "Điều 1. Phạm vi điều chỉnh .......... 3"
_TOC_LEADER = re.compile(r"\.{3,}\s*\d+\s*$")
_TOC_TITLE = re.compile(r"^\s*(MỤC\s*LỤC|DANH\s*MỤC)\b", re.IGNORECASE)

_PAGE_NO = re.compile(r"^\s*(\d{1,3}|[ivxlcdm]{1,6})\s*$", re.IGNORECASE)

_CONNECTIVE_START = (
    "của", "và", "hoặc", "này", "trong", "tại", "được", "quy định", "có",
    "về", "đến", "từ", "cho", "là", "bao gồm", "do", "khi", "nếu", "nhưng",
    "mà", "để", "với", "theo", "gồm", "phải", "không", "sau", "trước",
)
_CONNECTIVE_END = re.compile(
    r"(tại|theo|của|và|hoặc|đến|từ|trong|về|cho|gồm|khoản|điểm|số)\s*$",
    re.IGNORECASE,
)


def _looks_like_heading(
    remainder: str, next_line: str, prev_line: str, *, strict_gap: bool
) -> bool:
    """Kiểm tra một dòng "Điều N …" có thực sự là tiêu đề Điều hay chỉ là dẫn chiếu.

    Dẫn chiếu thường bị ngắt dòng: "… theo quy định tại khoản 7\\nĐiều 124
    của Luật này" hoặc "Điều 82\\n của Luật này". Tiêu đề thật có tiêu đề viết
    hoa cùng dòng hoặc ở dòng kế tiếp.
    """
    rem = remainder.strip()
    if rem:
        # Tiêu đề Điều luôn bắt đầu bằng chữ hoa/số. Dẫn chiếu bị ngắt dòng
        # thường bắt đầu bằng chữ thường ("của Luật này", "và điểm a…").
        if rem[0].islower():
            return False
    else:
        nl = next_line.strip()
        if not nl or nl[0].islower():
            return False
    prev = prev_line.strip()
    if strict_gap and prev and not prev.endswith((".", ":", ";", "!", "?")):
        if _CONNECTIVE_END.search(prev):
            return False
    return True


@dataclass
class Article:
    number: str
    title: str
    text: str
    chapter: str = ""
    section: str = ""
    order: int = 0
    char_start: int = 0
    char_end: int = 0


@dataclass
class ParsedDocument:
    title: str = ""
    preamble: str = ""
    articles: list[Article] = field(default_factory=list)
    chapters: list[str] = field(default_factory=list)
    has_structure: bool = False


def _clean_heading_title(raw: str, limit: int = 300) -> str:
    raw = re.sub(r"\s+", " ", raw).strip(" .:-")
    raw = _TOC_LEADER.sub("", raw).strip()
    return raw[:limit]


def is_toc_like(text: str) -> bool:
    """Phát hiện đoạn mục lục (nhiều dấu chấm dẫn trang)."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return False
    if _TOC_TITLE.match(lines[0]):
        return True
    leader_lines = sum(1 for ln in lines if _TOC_LEADER.search(ln))
    return leader_lines >= max(2, len(lines) // 3)


def parse_legal_structure(text: str) -> ParsedDocument:
    """Tách văn bản thành các Điều kèm Chương/Mục tương ứng.

    Thuật toán quét theo dòng, ghi nhớ tiêu đề Chương/Mục gần nhất. Nội dung
    trước Điều đầu tiên được coi là phần căn cứ/tiêu đề (preamble).
    """
    doc = ParsedDocument()
    lines = text.split("\n")

    # Tiền xử lý: bỏ dòng chỉ có số trang.
    offsets: list[int] = []
    pos = 0
    for line in lines:
        offsets.append(pos)
        pos += len(line) + 1

    current_chapter = ""
    current_section = ""
    pending_article: dict | None = None
    preamble_parts: list[str] = []
    order = 0
    last_article_num = 0
    prev_nonempty = ""

    def close(idx: int) -> None:
        nonlocal pending_article
        if not pending_article:
            return
        end = offsets[idx] if idx < len(offsets) else len(text)
        body = text[pending_article["start"]:end].strip()
        body = "\n".join(
            ln for ln in body.split("\n") if not _PAGE_NO.match(ln)
        ).strip()
        title = pending_article["title"]
        # Tiêu đề có thể nằm ở dòng kế tiếp nếu dòng "Điều N." trống.
        if not title:
            first_line = body.split("\n", 1)[0].strip() if body else ""
            if first_line and len(first_line) < 220 and not first_line.endswith("."):
                title = first_line
                body = body[len(first_line):].strip()
        doc.articles.append(
            Article(
                number=pending_article["number"],
                title=_clean_heading_title(title),
                text=body,
                chapter=pending_article["chapter"],
                section=pending_article["section"],
                order=pending_article["order"],
                char_start=pending_article["start"],
                char_end=end,
            )
        )
        pending_article = None

    def next_nonempty(idx: int) -> str:
        for j in range(idx + 1, min(len(lines), idx + 4)):
            if lines[j].strip():
                return lines[j]
        return ""

    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue

        m_ch = CHAPTER_RE.match(stripped)
        if m_ch and len(stripped) < 300:
            close(i)
            current_chapter = f"Chương {m_ch.group(1)}"
            if m_ch.group(2).strip():
                current_chapter += f". {_clean_heading_title(m_ch.group(2), 160)}"
            current_section = ""
            if current_chapter not in doc.chapters:
                doc.chapters.append(current_chapter)
            prev_nonempty = stripped
            continue

        m_sec = SECTION_RE.match(stripped)
        if m_sec and len(stripped) < 250:
            close(i)
            current_section = f"Mục {m_sec.group(1)}"
            if m_sec.group(2).strip():
                current_section += f". {_clean_heading_title(m_sec.group(2), 140)}"
            prev_nonempty = stripped
            continue

        if APPENDIX_RE.match(stripped):
            close(i)
            current_chapter = "Phụ lục"
            current_section = ""
            prev_nonempty = stripped
            continue

        m_art = ARTICLE_RE.match(stripped)
        if m_art:
            digits = re.sub(r"\D", "", m_art.group(1))
            num = int(digits) if digits else 0
            sequential = num == last_article_num + 1
            near_gap = last_article_num < num <= last_article_num + 2
            if num and (sequential or near_gap):
                ok = _looks_like_heading(
                    m_art.group(2),
                    next_nonempty(i),
                    prev_nonempty,
                    strict_gap=not sequential,
                )
                if ok:
                    close(i)
                    order += 1
                    pending_article = {
                        "number": m_art.group(1),
                        "title": m_art.group(2).strip(),
                        "chapter": current_chapter,
                        "section": current_section,
                        "order": order,
                        "start": offsets[i],
                    }
                    last_article_num = num
                    prev_nonempty = stripped
                    continue

        if pending_article is None:
            if len(preamble_parts) < 40:
                preamble_parts.append(stripped)
        prev_nonempty = stripped

    close(len(lines))
    doc.preamble = "\n".join(preamble_parts)
    doc.has_structure = len(doc.articles) >= 2
    return doc


def split_clauses(article_text: str) -> list[tuple[str, str]]:
    """Tách thân Điều thành các khoản.

    Trả về ``[(số_khoản, nội_dung)]``. Nếu không có khoản, trả về một phần tử
    với số khoản rỗng. Chỉ nhận "1." ở đầu dòng để tránh nhầm với số liệu.
    """
    lines = article_text.split("\n")
    clauses: list[tuple[str, list[str]]] = []
    expected = 1
    for line in lines:
        m = re.match(r"^\s*(\d+[a-z]?)\.\s+(.*)$", line)
        if m:
            raw_num = m.group(1)
            digits = re.sub(r"\D", "", raw_num)
            num = int(digits) if digits else 0
            is_next = num == expected or (not clauses and num == 1)
            if is_next:
                clauses.append((raw_num, [f"{raw_num}. {m.group(2)}"]))
                expected = num + 1
                continue
        if clauses:
            clauses[-1][1].append(line)
        else:
            clauses.append(("", [line]))
    if len(clauses) <= 1:
        return [("", article_text.strip())]
    out: list[tuple[str, str]] = []
    for num, parts in clauses:
        body = "\n".join(parts).strip()
        if body:
            out.append((num, body))
    return out
