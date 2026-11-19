"""Phân tích câu hỏi: loại câu hỏi, tham chiếu Điều, tên văn bản, mở rộng từ."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..text.tokenizer import expand_query_terms, fold_diacritics

_ARTICLE_REF = re.compile(r"(?:điều|dieu)\s+(\d+[a-z]?)", re.IGNORECASE)
_CLAUSE_REF = re.compile(r"khoản\s+(\d+[a-z]?)", re.IGNORECASE)

# "… để được hưởng lương hưu" ⇒ người hỏi thực chất muốn biết *điều kiện hưởng*.
# Mẫu này giúp truy vấn khớp tiêu đề "Đối tượng và điều kiện hưởng …" của luật.
_CONDITION_INTENT = re.compile(
    r"để\s+(?:được\s+)?(hưởng|nhận|miễn|giảm|vay|nghỉ|tạm hoãn)\s+([^?.!,;]{2,60})",
    re.IGNORECASE,
)

_TYPE_PATTERNS: list[tuple[str, tuple[str, ...]]] = [
    ("age", ("độ tuổi", "bao nhiêu tuổi", "tuổi nghỉ hưu", "tuổi kết hôn")),
    ("duration", ("bao lâu", "thời hạn", "thời gian", "mấy ngày", "bao nhiêu ngày", "bao nhiêu tháng", "thời hiệu")),
    ("amount", ("bao nhiêu", "mức phạt", "mức hưởng", "mức lương", "số tiền", "trợ cấp", "lệ phí", "phí", "tỷ lệ")),
    ("procedure", ("thủ tục", "hồ sơ", "trình tự", "cần giấy tờ", "cần những gì", "điều kiện")),
    ("definition", ("là gì", "khái niệm", "được hiểu là", "định nghĩa")),
    ("yesno", ("có phải", "có được", "đúng không", "được không", "có bắt buộc", "có quyền", "có được hưởng")),
]


@dataclass
class QueryAnalysis:
    raw: str
    normalized: str
    question_type: str = "general"
    article_ref: str = ""
    clause_ref: str = ""
    doc_hint: str = ""          # doc_id nếu nhận diện được tên văn bản
    doc_hint_label: str = ""
    expansions: list[str] = field(default_factory=list)
    search_query: str = ""


# Bí danh phổ biến → cụm từ nhận diện trong tiêu đề văn bản.
# Khoá là doc_id trong corpus demo.
DOC_ALIASES: dict[str, tuple[str, ...]] = {
    "luat-dat-dai-2024": ("luật đất đai", "luat dat dai", "đất đai 2024", "luật đất đai 2024"),
    "bo-luat-lao-dong-2019": ("bộ luật lao động", "bo luat lao dong", "luật lao động", "bllđ 2019"),
    "luat-nha-o-2023": ("luật nhà ở", "luat nha o", "nhà ở 2023"),
    "luat-can-cuoc-2023": ("luật căn cước", "luat can cuoc", "căn cước 2023"),
    "luat-bao-hiem-xa-hoi-2024": (
        "luật bảo hiểm xã hội",
        "luat bao hiem xa hoi",
        "luật bhxh",
        "bhxh 2024",
    ),
    "luat-hon-nhan-va-gia-dinh-2014": (
        "luật hôn nhân",
        "luat hon nhan",
        "hôn nhân và gia đình",
    ),
    "luat-doanh-nghiep-2020": ("luật doanh nghiệp", "luat doanh nghiep", "doanh nghiệp 2020"),
}


def detect_question_type(query: str) -> str:
    q = query.lower()
    for label, needles in _TYPE_PATTERNS:
        if any(n in q for n in needles):
            return label
    # Chỉ coi là câu hỏi có/không khi có dấu hiệu hỏi rõ ràng. Không dùng
    # "được" đơn thuần vì nhiều câu hỏi định nghĩa/liệt kê cũng chứa từ này
    # (ví dụ "Những đối tượng nào được hưởng chính sách...").
    if q.rstrip().endswith(
        ("không?", "không", "chưa?", "phải không?", "đúng không?", "được không?")
    ):
        return "yesno"
    return "general"


def detect_doc_hint(query: str, docs: list | None, aliases: dict | None = None) -> tuple[str, str]:
    """Tìm văn bản được nhắc tới trong câu hỏi.

    Ưu tiên khớp bí danh đã cấu hình, sau đó khớp tiêu đề đầy đủ của corpus.
    """
    folded_q = fold_diacritics(query.lower())
    table = aliases if aliases is not None else DOC_ALIASES
    for key, names in table.items():
        for name in names:
            if fold_diacritics(name.lower()) in folded_q:
                return key, name
    if docs:
        for doc in docs:
            title_f = fold_diacritics(doc.title.lower())
            # So khớp 3-gram đầu của tiêu đề (bỏ năm, số hiệu).
            core = re.sub(r"\b(19|20)\d{2}\b", " ", title_f)
            words = [w for w in re.findall(r"\w+", core) if len(w) > 2][:8]
            if len(words) >= 3:
                phrase = " ".join(words[:5])
                if phrase in folded_q:
                    return doc.doc_id, doc.title
    return "", ""


def analyze_query(query: str, docs: list | None = None, *, expand: bool = True) -> QueryAnalysis:
    normalized = re.sub(r"\s+", " ", query).strip()
    analysis = QueryAnalysis(raw=query, normalized=normalized)
    analysis.question_type = detect_question_type(normalized)
    m = _ARTICLE_REF.search(normalized)
    if m:
        analysis.article_ref = m.group(1)
    mc = _CLAUSE_REF.search(normalized)
    if mc:
        analysis.clause_ref = mc.group(1)
    analysis.doc_hint, analysis.doc_hint_label = detect_doc_hint(normalized, docs)
    if expand:
        analysis.expansions = expand_query_terms(normalized)
        intent = _CONDITION_INTENT.search(normalized)
        if intent:
            target = re.sub(r"\s+", " ", intent.group(2)).strip()
            phrase = f"điều kiện {intent.group(1).lower()} {target}"
            if phrase not in analysis.expansions:
                analysis.expansions.append(phrase)
    parts = [normalized] + analysis.expansions
    analysis.search_query = " ".join(parts)
    return analysis
