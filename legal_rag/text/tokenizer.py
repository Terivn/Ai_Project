"""Tokenizer và chuẩn hoá truy vấn cho tiếng Việt.

Tiếng Việt là ngôn ngữ đơn âm tiết nhưng có nhiều từ ghép ("đất đai",
"bảo hiểm xã hội"). Ta kết hợp:

* unigram đã bỏ dấu (bắt truy vấn không dấu),
* unigram giữ dấu (tăng độ chính xác),
* bigram đã bỏ dấu (bắt cụm danh từ, giảm nhiễu do trùng dấu).
"""

from __future__ import annotations

import re
import unicodedata

_TOKEN_RE = re.compile(r"[0-9A-Za-zÀ-ỹĐđ]+", re.UNICODE)
_SPACE_RE = re.compile(r"\s+")

# Hư từ / từ nối. KHÔNG loại phủ định ("không", "chưa", "chẳng") và
# động từ tình thái ("phải", "được", "có") vì chúng đổi nghĩa quy phạm.
STOPWORDS: frozenset[str] = frozenset(
    """
    và của là các những cho trong khi thì mà để với theo tại từ đến về do bởi
    nếu như trên dưới ra vào này đó kia ấy một các mỗi mọi nhiều ít rất quá
    đã đang sẽ vừa mới cũng chỉ còn lại nữa vậy thế nhưng hoặc hay bị bởi vì
    nên bởi vậy tuy dù rằng ai gì nào đâu sao bao nhiêu
    """.split()
)

# Từ đồng nghĩa / viết tắt thường gặp trong câu hỏi pháp luật.
SYNONYMS: dict[str, list[str]] = {
    "sổ đỏ": ["giấy chứng nhận quyền sử dụng đất", "quyền sử dụng đất"],
    "sổ hồng": ["giấy chứng nhận quyền sử dụng đất", "quyền sở hữu nhà ở"],
    "cmnd": ["căn cước công dân", "chứng minh nhân dân"],
    "cccd": ["căn cước công dân"],
    "tnhh": ["trách nhiệm hữu hạn"],
    "cttnhh": ["công ty trách nhiệm hữu hạn"],
    "bhxh": ["bảo hiểm xã hội"],
    "bhyt": ["bảo hiểm y tế"],
    "bhtn": ["bảo hiểm thất nghiệp"],
    "tnld": ["tai nạn lao động"],
    "nsdlđ": ["người sử dụng lao động"],
    "nlđ": ["người lao động"],
    "hđlđ": ["hợp đồng lao động"],
    "cư trú": ["thường trú", "tạm trú", "nơi ở"],
    "ly hôn": ["chấm dứt hôn nhân", "thuận tình ly hôn"],
    "thôi việc": ["chấm dứt hợp đồng lao động"],
    "sa thải": ["kỷ luật sa thải"],
    "thử việc": ["thời gian thử việc"],
    "nghỉ hưu": ["tuổi nghỉ hưu", "hưu trí"],
    "thời hạn sử dụng": ["giá trị sử dụng", "có giá trị đến"],
    "thời hạn": ["thời gian", "thời hiệu"],
    "mức phạt": ["xử phạt", "phạt tiền"],
    "kết hôn": ["đăng ký kết hôn", "nam nữ kết hôn"],
    "nghỉ phép": ["nghỉ hằng năm", "ngày nghỉ hằng năm"],
    "lương hưu": ["mức lương hưu hằng tháng", "hưởng lương hưu"],
    "thành lập công ty": [
        "đăng ký doanh nghiệp",
        "hồ sơ đăng ký doanh nghiệp",
        "thành lập doanh nghiệp",
    ],
    "thành lập doanh nghiệp": ["đăng ký doanh nghiệp", "hồ sơ đăng ký doanh nghiệp"],
    "thủ tục": ["trình tự", "hồ sơ"],
    "đất": ["đất đai", "thửa đất"],
    "nhà": ["nhà ở"],
    "doanh nghiệp": ["công ty", "tổ chức kinh tế"],
    "vốn điều lệ": ["vốn góp", "cổ phần"],
}

_NEGATIONS = frozenset({"không", "chưa", "chẳng", "khong", "chua", "chang"})


def fold_diacritics(text: str) -> str:
    """Bỏ dấu tiếng Việt: "đất đai" → "dat dai"."""
    if not text:
        return ""
    text = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def basic_tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def tokenize(
    text: str,
    *,
    ngrams: int = 2,
    keep_stopwords: bool = False,
    add_folded: bool = True,
    with_diacritics: bool = True,
) -> list[str]:
    """Trả về danh sách token đã chuẩn hoá để đưa vào BM25.

    Token unigram giữ dấu được thêm dưới dạng ``w:<token>``; unigram bỏ dấu là
    ``f:<token>``; bigram bỏ dấu là ``b:<tok1>_<tok2>``. Tiền tố giúp tránh
    va chạm giữa các loại token và thuận tiện khi debug.
    """
    text = text.lower()
    raw = basic_tokens(text)
    out: list[str] = []

    content_raw = [t for t in raw if keep_stopwords or t not in STOPWORDS]
    folded = [fold_diacritics(t) for t in content_raw]

    for orig, fold in zip(content_raw, folded):
        if not fold:
            continue
        if with_diacritics:
            out.append(f"w:{orig}")
        if add_folded:
            out.append(f"f:{fold}")

    if ngrams >= 2:
        # Bigram trên chuỗi đã bỏ hư từ nhưng vẫn giữ phủ định.
        for a, b in zip(folded, folded[1:]):
            if a and b and len(a) > 1 and len(b) > 1:
                out.append(f"b:{a}_{b}")
    return out


def content_terms(text: str) -> list[str]:
    """Danh sách âm tiết nội dung (bỏ dấu) dùng cho matching mềm / MMR."""
    return [
        fold_diacritics(t)
        for t in basic_tokens(text)
        if t not in STOPWORDS and not t.isdigit()
    ]


def has_negation(text: str) -> bool:
    return any(t in _NEGATIONS for t in basic_tokens(text))


def expand_query_terms(query: str) -> list[str]:
    """Sinh thêm truy vấn mở rộng từ viết tắt/đồng nghĩa (giữ nguyên bản gốc)."""
    folded_query = fold_diacritics(query.lower())
    extras: list[str] = []
    for key, syns in SYNONYMS.items():
        key_folded = fold_diacritics(key)
        if re.search(rf"(?<!\w){re.escape(key_folded)}(?!\w)", folded_query):
            extras.extend(syns)
    # Giữ thứ tự, bỏ trùng.
    seen: set[str] = set()
    unique: list[str] = []
    for e in extras:
        e_f = fold_diacritics(e)
        if e_f not in seen:
            seen.add(e_f)
            unique.append(e)
    return unique[:8]


def snippet(text: str, max_chars: int = 240) -> str:
    text = _SPACE_RE.sub(" ", text).strip()
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars].rsplit(" ", 1)[0]
    return cut + "…"
