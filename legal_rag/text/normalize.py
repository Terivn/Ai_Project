"""Chuẩn hoá văn bản tiếng Việt trước khi phân tích cấu trúc.

Văn bản pháp luật Việt Nam thường được tải về từ PDF/HTML với nhiều lỗi:
ngắt dòng giữa từ, tiêu đề trang lặp lại, khoảng trắng thừa, ký tự full-width.
Module này xử lý các lỗi đó nhưng **giữ nguyên dấu** vì dấu tiếng Việt mang
thông tin ngữ nghĩa (ví dụ "mã" ≠ "ma").
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff\u00ad"), None)

# Tiêu đề/ký hiệu trang thường gặp khi trích xuất PDF công báo.
_PAGE_HEADER_PATTERNS = [
    re.compile(r"^\s*C[ÔO]NG\s+B[ÁA]O\s*[/\-–].*$", re.IGNORECASE),
    re.compile(r"^\s*Trang\s+\d+\s*(/\s*\d+)?\s*$", re.IGNORECASE),
    re.compile(r"^\s*-\s*\d+\s*-\s*$"),
    re.compile(r"^\s*\d{1,3}\s*$"),  # số trang đứng một mình
    # Nhãn UI của một số trang văn bản luật trực tuyến.
    re.compile(r"^\s*(Đang theo dõi|Theo dõi|Xem thêm|Chia sẻ|Bình luận|Lưu văn bản)\s*$", re.IGNORECASE),
]

_SENT_END = tuple(".:;!?…")
_HEADING_LIKE = re.compile(
    r"^(Điều|Chương|Mục|Phần|Phụ lục|Khoản)\s+\S+", re.IGNORECASE
)
_CLAUSE_START = re.compile(r"^\s*(\d+[\.\)]|[a-zđ][\)\.])\s+", re.IGNORECASE)


def normalize_unicode(text: str) -> str:
    """Chuẩn hoá NFC, sửa các ký tự Latinh dễ bị thay thế khi copy/OCR."""
    if not text:
        return ""
    text = text.translate(_ZERO_WIDTH)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = (
        text.replace("Ð", "Đ")
        .replace("ð", "đ")
        .replace("–", "-")
        .replace("—", "-")
        .replace("‘", "'")
        .replace("’", "'")
        .replace("“", '"')
        .replace("”", '"')
        .replace("\u00a0", " ")
        .replace("\u2028", "\n")
        .replace("\u2029", "\n")
    )
    # Full-width digits/letters (bảng biểu từ web).
    text = unicodedata.normalize("NFKC", text)
    return unicodedata.normalize("NFC", text)


def dehyphenate(text: str) -> str:
    """Nối từ bị ngắt bằng gạch nối ở cuối dòng: ``quy-\\nđịnh`` → ``quy định``."""
    return re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", " ", text)


def strip_page_furniture(text: str) -> str:
    """Xoá tiêu đề công báo, số trang, dòng chỉ có số."""
    lines = text.split("\n")
    kept: list[str] = []
    for line in lines:
        s = line.strip()
        if not s:
            kept.append("")
            continue
        if any(p.match(s) for p in _PAGE_HEADER_PATTERNS):
            continue
        kept.append(line.rstrip())
    return "\n".join(kept)


def strip_repeated_edges(text: str, max_ratio: float = 0.6) -> str:
    """Loại bỏ header/footer lặp lại trên nhiều trang.

    Văn bản PDF thường có cùng một dòng tiêu đề ở đầu mỗi trang. Nếu một dòng
    ngắn xuất hiện ở hơn ``max_ratio`` số trang thì coi là rác và xoá.
    """
    pages = [p for p in text.split("\f") if p.strip()]
    if len(pages) < 3:
        return text

    edge_counter: Counter[str] = Counter()
    for page in pages:
        lines = [ln.strip() for ln in page.split("\n") if ln.strip()]
        edges = set(lines[:2] + lines[-2:])
        edge_counter.update(e for e in edges if len(e) <= 160)

    threshold = max(3, int(len(pages) * max_ratio))
    junk = {line for line, count in edge_counter.items() if count >= threshold}

    out_pages: list[str] = []
    for page in pages:
        lines = page.split("\n")
        cleaned = [ln for ln in lines if ln.strip() not in junk]
        out_pages.append("\n".join(cleaned))
    return "\f".join(out_pages)


def join_broken_lines(text: str) -> str:
    """Ghép các dòng bị ngắt giữa câu do trình bày PDF/HTML.

    Chỉ ghép khi dòng trước không kết thúc câu và dòng sau bắt đầu bằng chữ
    thường hoặc dấu mở ngoặc — tránh làm hỏng tiêu đề "Điều 1." hay khoản "1.".
    """
    lines = [ln.strip() for ln in text.split("\n")]
    out: list[str] = []
    for line in lines:
        if not line:
            out.append("")
            continue
        if not out or not out[-1]:
            out.append(line)
            continue
        prev = out[-1]
        ends_sentence = prev.endswith(_SENT_END) or _HEADING_LIKE.match(prev)
        starts_new_block = bool(_CLAUSE_START.match(line)) or line[0].isupper()
        if (not ends_sentence) and (not starts_new_block) and len(prev) > 40:
            out[-1] = prev + " " + line
        else:
            out.append(line)
    return "\n".join(out)


def collapse_whitespace(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_legal_text(text: str, *, repeated_edges: bool = True) -> str:
    """Pipeline chuẩn hoá đầy đủ cho một văn bản pháp luật."""
    text = normalize_unicode(text)
    if repeated_edges:
        text = strip_repeated_edges(text)
    text = strip_page_furniture(text)
    text = dehyphenate(text)
    text = join_broken_lines(text)
    text = collapse_whitespace(text)
    return text


# Ranh giới khoản/điểm nằm ở đầu dòng: "1. ", "a) ", "đ) " …
# Không tách theo "Điều N" vì cụm này còn xuất hiện giữa câu ("… khoản 10
# Điều 76 của Luật này …") do PDF ngắt dòng.
_CLAUSE_LINE = re.compile(
    r"\n(?=\s*(?:\d+[\.\)]|[a-zđ][\)\.])\s+)",
    re.IGNORECASE,
)


def sentence_split(text: str) -> list[str]:
    """Tách câu thô nhưng tôn trọng cấu trúc khoản/điểm của văn bản luật.

    Văn bản luật thường liệt kê các điểm ``a) …; b) …;`` trong cùng một khoản,
    nên nếu chỉ tách theo dấu câu thì cả khoản (có khi gần 800 ký tự) bị coi là
    một "câu" và bị loại khỏi bước trích xuất. Vì vậy ta tách trước tại các
    nhãn khoản/điểm ở đầu dòng, sau đó mới tách theo dấu câu.
    """
    text = text.strip()
    if not text:
        return []
    out: list[str] = []
    for block in _CLAUSE_LINE.split(text):
        block = block.strip()
        if not block:
            continue
        # Gộp các dòng bị ngắt giữa câu trước khi tách theo dấu câu.
        block = re.sub(r"[ \t]*\n[ \t]*", " ", block)
        # Giữ nhãn "1.", "a)" gắn với nội dung: nếu tách theo dấu câu, "1. Đất ở."
        # sẽ vỡ thành "1." và "Đất ở.".
        marker = _CLAUSE_START.match(block)
        head = block[: marker.end()] if marker else ""
        rest = block[marker.end() :] if marker else block
        pieces = re.split(r"(?<=[\.;:!?])\s+(?=[A-ZĐ0-9])", rest)
        parts = [head + pieces[0]] + pieces[1:]
        for part in parts:
            part = part.strip()
            if not part:
                continue
            if len(part) > 420:
                out.extend(
                    p.strip() for p in re.split(r"(?<=[\.;])\s+", part) if p.strip()
                )
            else:
                out.append(part)
    return out


def word_count(text: str) -> int:
    return len(re.findall(r"\w+", text, flags=re.UNICODE))
