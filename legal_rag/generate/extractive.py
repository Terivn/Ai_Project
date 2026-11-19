"""Trích xuất câu trả lời trực tiếp từ ngữ liệu (chế độ không cần LLM).

Chế độ này đảm bảo hệ thống chạy được offline và luôn truy vết được câu trả lời
về đúng câu/đoạn trong văn bản. Thuật toán chấm điểm câu dựa trên:

* độ phủ từ khoá truy vấn (IDF ước lượng trong tập câu ứng viên),
* khớp đặc trưng loại câu hỏi (số tiền, thời hạn, độ tuổi…),
* khớp tiêu đề Điều,
* vị trí câu trong đoạn và điểm rerank của chunk.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from ..text.normalize import sentence_split
from ..text.tokenizer import content_terms, fold_diacritics
from ..types import Citation, ScoredChunk

_GENERIC = {
    "quy", "dinh", "phap", "luat", "theo", "nao", "gi", "bao", "nhieu", "ra", "sao",
    "co", "khong", "duoc", "la", "cua", "va", "thi", "khi", "cho", "trong", "tai",
    "tu", "den", "ve", "mot", "cac", "nhung", "nay", "do", "hoi", "hay", "biet",
    "cho", "toi", "minh", "vay", "a", "nhe", "giup", "can", "phai", "nhu", "the",
    "neu", "thi", "roi", "chi", "con", "lai", "cung", "voi", "de", "ma", "hoi",
}


def _q_terms(text: str) -> list[str]:
    return [t for t in content_terms(text) if t not in _GENERIC and len(t) > 1]


def _sentence_features(qtype: str, sentence: str) -> float:
    low = sentence.lower()
    if qtype == "duration":
        if re.search(r"\d+\s*(ngày|tháng|năm|tuần|giờ)", low):
            return 1.0
        return 0.3 if any(w in low for w in ("thời hạn", "thời gian", "thời hiệu")) else 0.0
    if qtype == "amount":
        return 1.0 if re.search(r"\d[\d\.,]*\s*(đồng|triệu|tỷ|%|lần)", low) else 0.0
    if qtype == "age":
        return 1.0 if re.search(r"\d+\s*tuổi", low) else 0.0
    if qtype == "procedure":
        return 1.0 if any(w in low for w in ("hồ sơ", "thủ tục", "trình tự")) else 0.0
    if qtype == "yesno":
        return 1.0 if any(w in low for w in ("không được", "được phép", "phải", "có trách nhiệm")) else 0.0
    if qtype == "definition":
        return 1.0 if re.search(r"\b(là|được hiểu là)\b", low) else 0.0
    return 0.0


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


_HINT_PAIRS = (
    ("tối đa", ("tối đa", "cao nhất", "nhiều nhất")),
    ("tối thiểu", ("tối thiểu", "thấp nhất", "ít nhất")),
    ("ít nhất", ("ít nhất", "tối thiểu")),
    ("nhiều nhất", ("nhiều nhất", "tối đa")),
    ("cao nhất", ("cao nhất", "tối đa")),
    ("thấp nhất", ("thấp nhất", "tối thiểu")),
)


def _hint_bonus(question: str, sentence: str) -> float:
    """Khớp ràng buộc cực trị trong câu hỏi ("tối đa", "ít nhất"…).

    Câu hỏi "mức tối đa là bao nhiêu" cần đúng câu chứa "mức tối đa", không
    phải câu chỉ nhắc tới cùng chủ đề.
    """
    q = question.lower()
    s = sentence.lower()
    for q_hint, s_hints in _HINT_PAIRS:
        if q_hint in q and any(h in s for h in s_hints):
            return 1.0
    return 0.0


def _is_heading(sentence: str) -> bool:
    s = sentence.strip()
    return bool(re.match(r"^(Điều|Chương|Mục|Phần)\s+\S+", s)) and len(s) < 160


_ARTICLE_HEAD = re.compile(r"^\s*Điều\s+\d+[a-z]?\.\s*[^\n]*\n?", re.IGNORECASE)

_ENUM_MARKERS = (
    "bao gồm",
    "gồm những",
    "gồm các",
    "gồm có",
    "những gì",
    "các trường hợp",
    "những trường hợp",
    "các đối tượng",
    "những đối tượng",
    "những loại",
    "các loại",
    "điều kiện",
    "các điều kiện",
)

_LIST_ITEM = re.compile(r"^\s*(?:\d+[\.\)]|[a-zđ][\)\.])\s+", re.IGNORECASE)


def _is_list_item(sentence: str) -> bool:
    """Câu có mở đầu bằng nhãn khoản/điểm: "a) …", "2. …", "đ) …"."""
    return bool(_LIST_ITEM.match(sentence)) and len(sentence) <= 700


def _is_lead_in(sentence: str) -> bool:
    """Câu dẫn nhập kết thúc bằng dấu hai chấm, mở ra danh mục phía sau."""
    s = sentence.strip()
    return s.endswith(":") and len(s) < 400


def _is_enumeration(question: str) -> bool:
    q = question.lower()
    return any(marker in q for marker in _ENUM_MARKERS)


def _body_without_heading(raw: str) -> str:
    """Bỏ dòng tiêu đề "Điều N. Tên điều" trước khi tách câu.

    Nếu giữ lại, bộ tách câu đôi khi tạo ra mảnh vô nghĩa kiểu
    "Độ tuổi cấp đổi thẻ căn cước 1." và mảnh đó bị chọn vào câu trả lời.
    """
    return _ARTICLE_HEAD.sub("", (raw or "").strip(), count=1)


def select_sentences(
    question: str,
    chunks: list[ScoredChunk],
    *,
    qtype: str = "general",
    max_sentences: int = 5,
) -> list[tuple[ScoredChunk, str, float]]:
    """Chọn các câu trả lời tốt nhất kèm chunk nguồn và điểm."""
    q_terms = _q_terms(question)
    q_set = set(q_terms)
    if not q_set or not chunks:
        return []

    enumeration = _is_enumeration(question)
    if enumeration:
        # Câu hỏi liệt kê cần đủ các điểm a), b), c)… nên nới hạn mức câu.
        max_sentences = max(max_sentences, 12)
    per_article_cap = 12 if enumeration else 4
    top_key = (chunks[0].chunk.doc_id, chunks[0].chunk.article_no)

    pool: list[tuple[ScoredChunk, str, int]] = []
    for cand in chunks:
        body = _body_without_heading(cand.chunk.raw_text or cand.chunk.text)
        for idx, sent in enumerate(sentence_split(body)):
            is_item = _is_list_item(sent)
            # Điểm liệt kê thường rất ngắn ("1. Đất ở.") nhưng lại chính là
            # nội dung cần trả lời, nên hạ ngưỡng riêng cho chúng.
            min_len = 8 if is_item else 25
            min_terms = 1 if is_item else 3
            if (
                min_len <= len(sent) <= 700
                and not _is_heading(sent)
                and len(_q_terms(sent)) >= min_terms
            ):
                pool.append((cand, sent, idx))
    if not pool:
        return []

    df: Counter[str] = Counter()
    sent_terms: list[set[str]] = []
    for _, sent, _ in pool:
        terms = set(_q_terms(sent))
        sent_terms.append(terms)
        df.update(terms)
    n = len(pool)
    idf = {t: math.log(1 + n / (1 + df[t])) for t in q_set}
    total_idf = sum(idf.values()) or 1.0

    max_chunk_score = max((c.score for c in chunks), default=1.0) or 1.0
    scored: list[tuple[ScoredChunk, str, float, set[str]]] = []
    for (cand, sent, pos), terms in zip(pool, sent_terms):
        matched = q_set & terms
        coverage = sum(idf[t] for t in matched) / total_idf
        feat = _sentence_features(qtype, sent)
        title_terms = set(_q_terms(cand.chunk.article_title))
        title_hit = len(q_set & title_terms) / max(1, len(q_set))
        prior = max(0.0, min(1.0, cand.score / max_chunk_score))
        pos_bonus = 0.05 if pos <= 2 else 0.0
        group_bonus = (
            0.10
            if (cand.chunk.doc_id, cand.chunk.article_no) == top_key
            else 0.0
        )
        score = (
            0.58 * coverage
            + 0.15 * feat
            + 0.10 * title_hit
            + 0.12 * prior
            + pos_bonus
            + group_bonus
            + 0.10 * _hint_bonus(question, sent)
        )
        if len(sent) > 550:
            score -= 0.05
        # Câu dẫn nhập ("… sau đây:", "… như sau:") chỉ mở đầu danh mục, không
        # phải nội dung trả lời — hạ nhẹ để nhường chỗ cho chính các điểm.
        if sent.rstrip().endswith(":"):
            score -= 0.08
        # Câu hỏi liệt kê: ưu tiên nhẹ cho chính các điểm liệt kê.
        if enumeration and _is_list_item(sent):
            score += 0.05
        # Câu ở chunk kém liên quan phải có độ phủ cao mới được chọn.
        if prior < 0.85 and coverage < 0.35:
            continue
        scored.append((cand, sent, score, terms))

    scored.sort(key=lambda x: -x[2])
    selected: list[tuple[ScoredChunk, str, float]] = []
    chosen_terms: list[set[str]] = []
    chosen_heads: set[str] = set()
    per_article: Counter[str] = Counter()

    def _head(text: str) -> str:
        return re.sub(r"\W+", " ", text.lower()).strip()[:110]

    for cand, sent, score, terms in scored:
        if len(selected) >= max_sentences:
            break
        if score < 0.16:
            break
        article_key = f"{cand.chunk.doc_id}:{cand.chunk.article_no}"
        if per_article[article_key] >= per_article_cap:
            continue
        if any(_jaccard(terms, prev) > 0.72 for prev in chosen_terms):
            continue
        # Chunk cha bị cắt chồng lấn có thể lặp lại nguyên một câu; chỉ giữ bản đầu.
        head = _head(sent)
        if head in chosen_heads:
            continue
        selected.append((cand, sent, score))
        chosen_terms.append(terms)
        chosen_heads.add(head)
        per_article[article_key] += 1

    # Bổ sung các điểm ngay sau câu dẫn nhập: "… như sau:" thường đi kèm
    # danh mục a), b), c)… mà từng điểm riêng lẻ có thể không đủ điểm để lọt
    # vào top. Ghép chúng vào để câu trả lời không bị cụt.
    if selected:
        chosen = {(c.chunk.chunk_id, s) for c, s, _ in selected}
        by_chunk: dict[str, list[tuple[int, str, ScoredChunk]]] = {}
        for cand, sent, idx in pool:
            by_chunk.setdefault(cand.chunk.chunk_id, []).append((idx, sent, cand))
        budget = max_sentences + (4 if enumeration else 2)
        extras: list[tuple[ScoredChunk, str, float]] = []
        for cand, sent, score in list(selected):
            if not _is_lead_in(sent):
                continue
            started = False
            for _, s2, c2 in sorted(by_chunk.get(cand.chunk.chunk_id, [])):
                if not started:
                    started = s2 == sent
                    continue
                if not _is_list_item(s2):
                    break
                if (c2.chunk.chunk_id, s2) in chosen:
                    continue
                extras.append((c2, s2, max(0.0, score - 0.02)))
                chosen.add((c2.chunk.chunk_id, s2))
                if len(selected) + len(extras) >= budget:
                    break
            if len(selected) + len(extras) >= budget:
                break
        selected.extend(extras)

    # Sắp xếp theo mức liên quan để ưu tiên đúng điều luật, không theo thứ tự file.
    selected.sort(key=lambda x: -x[2])
    return selected


def compose_answer(
    selected: list[tuple[ScoredChunk, str, float]],
    *,
    max_groups: int = 2,
) -> tuple[str, list[Citation]]:
    """Ghép câu trả lời theo nhóm Điều, mỗi nhóm một trích dẫn."""
    if not selected:
        return "", []

    groups: dict[str, list[tuple[ScoredChunk, str, float]]] = {}
    for cand, sent, score in selected:
        key = cand.chunk.parent_id or cand.chunk.chunk_id
        groups.setdefault(key, []).append((cand, sent, score))

    ordered = sorted(
        groups.values(),
        key=lambda g: (-max(s for _, _, s in g), g[0][0].chunk.order),
    )
    if ordered:
        top_group_score = max(s for _, _, s in ordered[0])
        # Chỉ ghép nhóm Điều thứ hai khi độ liên quan xấp xỉ nhóm đầu; tránh
        # đưa điều khoản chỉ "na ná" vào câu trả lời.
        kept = [ordered[0]]
        for group in ordered[1:]:
            if len(kept) >= max_groups:
                break
            if max(s for _, _, s in group) >= top_group_score * 0.95:
                kept.append(group)
        ordered = kept

    citations: list[Citation] = []
    blocks: list[str] = []
    for idx, group in enumerate(ordered, start=1):
        cand = group[0][0]
        c = cand.chunk
        # Câu trả lời trực tiếp nhất đứng đầu, các câu bổ trợ theo sau.
        sents = sorted(group, key=lambda x: -x[2])
        # Giữ tối đa 12 câu/nhóm để đủ các điểm liệt kê mà không quá dài.
        if len(sents) > 12:
            sents = sents[:12]

        label = f"Điều {c.article_no}" if c.article_no else c.doc_title
        if c.article_title:
            label += f". {c.article_title}"
        head = f"Theo quy định tại {label} – {c.doc_title} [{idx}]:"
        bullets = "\n".join(f"- {s}" for _, s, _ in sents)
        blocks.append(f"{head}\n{bullets}")
        citations.append(
            Citation(
                index=idx,
                chunk_id=c.chunk_id,
                doc_title=c.doc_title,
                doc_id=c.doc_id,
                doc_number=c.doc_number,
                article_no=c.article_no,
                article_title=c.article_title,
                chapter=c.chapter,
                quote=" ".join(s for _, s, _ in sents)[:300],
                source_url=c.source_url,
            )
        )

    return "\n\n".join(blocks), citations


def confidence_score(
    question: str,
    chunks: list[ScoredChunk],
    selected: list[tuple[ScoredChunk, str, float]],
) -> float:
    """Điểm tin cậy đã hiệu chỉnh, tránh dùng cosine thô (bị lệch do anisotropy)."""
    if not chunks:
        return 0.0
    top = chunks[0]
    q_terms = _q_terms(question)
    coverage = float(top.components.get("coverage", 0.0))
    # Câu hỏi càng ít từ khoá thì độ phủ càng kém tin cậy.
    coverage_adj = coverage * min(1.0, len(q_terms) / 2.5)
    bm25 = float(top.components.get("bm25", 0.0))
    bm_norm = bm25 / (bm25 + 8.0) if bm25 > 0 else 0.0
    phrase = float(top.components.get("phrase", 0.0))
    title = float(top.components.get("title", 0.0))
    conf = (
        0.40 * coverage_adj
        + 0.28 * bm_norm
        + 0.14 * phrase
        + 0.10 * title
        + (0.08 if selected else 0.0)
    )
    # Câu hỏi nhiều từ khoá nhưng không khớp cụm nào và phủ thấp → hạ tin cậy.
    if len(q_terms) >= 3 and phrase < 0.15 and coverage < 0.7:
        conf *= 0.72
    return max(0.0, min(1.0, conf))
