"""Kiểm chứng câu trả lời LLM ở mức từng câu/claim (#5, W1-C5).

``Citation.quote`` do chương trình lấy thẳng từ chunk, nên kiểm tra "quote có
nằm trong nguồn" chỉ xác nhận marker hợp lệ — không bắt được câu bịa gắn với
nguồn thật. Module này đọc **chính câu LLM viết** và so với chunk mà câu đó
trích dẫn:

* mọi con số (thời hạn, mức tiền, tỷ lệ, ngày) trong câu phải xuất hiện trong
  chunk được dẫn;
* "Điều N" / "khoản K" được nhắc phải khớp Điều/Khoản của citation (hoặc được
  chính chunk đó nhắc tới);
* từ phủ định/ngoại lệ (không, chưa, trừ, ngoại lệ, cấm) có trong câu thì phải
  có trong nguồn.

Đây là **heuristic** chứ không phải kiểm chứng ngữ nghĩa: bắt được sai số liệu,
sai Điều, thêm phủ định; không bắt được diễn giải sai mà không đổi số/từ khoá.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

_MARKER = re.compile(r"\[\s*S?\s*(\d+(?:\s*[,;]\s*S?\s*\d+)*)\s*\]")
_ARTICLE = re.compile(r"\bđiều\s+(\d+[a-zđ]?)", re.IGNORECASE)
_CLAUSE = re.compile(r"\bkhoản\s+(\d+)", re.IGNORECASE)
# Số có thể có dấu chấm/phẩy ngăn cách hàng nghìn hoặc thập phân, kèm %.
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*\s*%?")
_NEGATIONS = ("không", "chưa", "trừ", "ngoại lệ", "nghiêm cấm", "cấm")
_SENTENCE_END = re.compile(r"(?<=[.!?;:])\s+(?=[A-ZÀ-Ỹ0-9\-•])|\n+")

# Ngưỡng theo issue #5.
MIN_CLAIM_SUPPORT = 0.7
MAX_INVALID_MARKER_RATIO = 0.3
MIN_KEPT_CHARS = 40


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").lower()


def _canon_number(raw: str) -> str:
    """'06' → '6'; '5.000.000' → '5000000'; '8,5%' → '8.5%'."""
    raw = raw.replace(" ", "")
    pct = raw.endswith("%")
    core = raw.rstrip("%")
    parts = re.split(r"[.,]", core)
    if len(parts) > 1 and all(len(p) == 3 for p in parts[1:]):
        core = "".join(parts)  # ngăn cách hàng nghìn
    elif len(parts) == 2:
        core = f"{parts[0]}.{parts[1]}"
    core = core.lstrip("0") or "0"
    if "." in core and core.startswith("."):
        core = "0" + core
    return core + ("%" if pct else "")


def numbers_in(text: str) -> set[str]:
    """Các con số "nội dung" trong câu (bỏ số Điều/Khoản và số marker)."""
    text = _MARKER.sub(" ", text or "")
    text = _ARTICLE.sub(" ", text)
    text = _CLAUSE.sub(" ", text)
    text = re.sub(r"\bđiểm\s+[a-zđ]\b", " ", text, flags=re.IGNORECASE)
    out: set[str] = set()
    for m in _NUMBER.finditer(text):
        token = m.group(0).strip()
        if token:
            out.add(_canon_number(token))
    return out


def _source_numbers(text: str) -> set[str]:
    nums = {_canon_number(m.group(0)) for m in _NUMBER.finditer(text or "")}
    # Nguồn có "8%" thì câu nói "8" vẫn khớp, và ngược lại.
    return nums | {n.rstrip("%") for n in nums}


def split_claims(text: str) -> list[str]:
    parts = [p.strip() for p in _SENTENCE_END.split(text or "")]
    return [p for p in parts if p and re.search(r"\w", p)]


@dataclass
class ClaimCheck:
    text: str
    markers: list[int]
    supported: bool
    reasons: list[str] = field(default_factory=list)


@dataclass
class ClaimReport:
    claims: list[ClaimCheck]
    total_markers: int
    valid_markers: int
    number_mismatch: bool

    @property
    def cited_claims(self) -> list[ClaimCheck]:
        return [c for c in self.claims if c.markers]

    @property
    def citation_faithfulness(self) -> float:
        """Marker hợp lệ / tổng marker (0 nếu không có marker nào)."""
        return self.valid_markers / self.total_markers if self.total_markers else 0.0

    @property
    def claim_support(self) -> float:
        """Claim có căn cứ / tổng claim có citation (0 nếu không có claim nào)."""
        cited = self.cited_claims
        return sum(1 for c in cited if c.supported) / len(cited) if cited else 0.0

    @property
    def invalid_marker_ratio(self) -> float:
        if not self.total_markers:
            return 0.0
        return 1.0 - self.valid_markers / self.total_markers

    @property
    def needs_guard(self) -> bool:
        """Điều kiện kích hoạt guard theo #5."""
        return (
            self.claim_support < MIN_CLAIM_SUPPORT
            or self.number_mismatch
            or self.invalid_marker_ratio > MAX_INVALID_MARKER_RATIO
        )

    def supported_text(self) -> str:
        """Chỉ giữ các câu có citation và được nguồn hỗ trợ."""
        return " ".join(c.text for c in self.claims if c.markers and c.supported).strip()

    @property
    def flagged_claims(self) -> list[ClaimCheck]:
        """Claim mà verifier đã gắn cờ (sai số liệu, sai Điều/Khoản, thêm phủ định,
        marker không trỏ tới nguồn nào)."""
        return [c for c in self.claims if c.reasons]

    def without_flagged(self, text: str) -> str:
        """Bỏ các claim bị gắn cờ khỏi ``text``, giữ nguyên bố cục phần còn lại.

        Dùng khi ``needs_guard`` không kích hoạt (claim_support vẫn ≥ ngưỡng)
        nhưng verifier đã phát hiện claim sai: claim đó không được trả cho người
        dùng (#36 R-02). ``text`` phải là chuỗi đã đưa vào :func:`verify_claims`.
        """
        pieces: list[str] = []
        pos = 0
        for claim in self.claims:
            at = text.find(claim.text, pos)
            if at < 0:  # không định vị được → ghép lại các câu không bị gắn cờ
                return " ".join(c.text for c in self.claims if not c.reasons).strip()
            if claim.reasons:
                end = at + len(claim.text)
                line_start = max(text.rfind("\n", 0, at) + 1, pos)
                tail = re.match(r"[ \t]*(?:\n|$)", text[end:])
                if not text[line_start:at].strip() and tail:
                    # Claim chiếm trọn một dòng → bỏ cả dòng, không để lại dòng trống.
                    pieces.append(text[pos:line_start])
                    pos = end + tail.end()
                else:
                    pieces.append(text[pos:at])
                    pos = end
                    if not text[line_start:at].strip():  # đầu dòng: bỏ khoảng trắng theo sau
                        pos += len(re.match(r"[ \t]*", text[end:]).group(0))
        pieces.append(text[pos:])
        lines = []
        for line in "".join(pieces).splitlines():
            if line.strip() and not re.search(r"\w", line):
                continue  # dòng chỉ còn ký hiệu gạch đầu dòng
            lines.append(re.sub(r"(?<=\S)[ \t]{2,}", " ", line).rstrip())
        return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


@dataclass
class SourceInfo:
    """Thông tin của một nguồn ``[S i]`` để đối chiếu claim."""

    text: str
    article_no: str = ""
    clause: str = ""


def verify_claims(text: str, sources: dict[int, SourceInfo]) -> ClaimReport:
    """Kiểm chứng câu trả lời ``text`` (còn marker ``[S i]``/``[i]`` gốc) với ``sources``."""
    claims: list[ClaimCheck] = []
    total = valid = 0
    mismatch = False
    all_numbers: set[str] = set()
    for src in sources.values():
        all_numbers |= _source_numbers(src.text)
    for sentence in split_claims(text):
        markers: list[int] = []
        for m in _MARKER.finditer(sentence):
            markers += [int(x) for x in re.findall(r"\d+", m.group(1))]
        total += len(markers)
        good = [n for n in markers if n in sources]
        valid += len(good)
        reasons: list[str] = []
        nums = numbers_in(sentence)
        if markers:
            if not good:
                reasons.append("marker không trỏ tới nguồn nào đã cung cấp")
            cited = [sources[n] for n in good]
            cited_text = _norm(" ".join(s.text for s in cited))
            cited_numbers = _source_numbers(cited_text)
            missing = sorted(n for n in nums if n not in cited_numbers)
            if good and missing:
                reasons.append("số liệu không có trong nguồn được dẫn: " + ", ".join(missing))
                mismatch = True
            for art in _ARTICLE.findall(_MARKER.sub(" ", sentence)):
                art = art.lower()
                if good and not any(s.article_no.lower() == art for s in cited) and not re.search(
                    rf"\bđiều\s+{re.escape(art)}\b", cited_text
                ):
                    reasons.append(f"Điều {art} không khớp Điều của nguồn được dẫn")
            for cl in _CLAUSE.findall(_MARKER.sub(" ", sentence)):
                if good and not any(s.clause == cl for s in cited) and not re.search(
                    rf"\bkhoản\s+{cl}\b", cited_text
                ):
                    reasons.append(f"khoản {cl} không khớp nguồn được dẫn")
            low = _norm(sentence)
            for neg in _NEGATIONS:
                if good and re.search(rf"\b{neg}\b", low) and not re.search(rf"\b{neg}\b", cited_text):
                    reasons.append(f"câu có '{neg}' nhưng nguồn không có (nghi đảo nghĩa)")
        else:
            # Câu không trích dẫn mà nêu con số lạ (không có trong bất kỳ nguồn
            # nào) cũng bị coi là bịa số liệu.
            unknown = sorted(n for n in nums if n not in all_numbers)
            if unknown:
                reasons.append("số liệu không có trong nguồn nào: " + ", ".join(unknown))
                mismatch = True
        claims.append(ClaimCheck(sentence, markers, supported=not reasons, reasons=reasons))
    return ClaimReport(claims=claims, total_markers=total, valid_markers=valid, number_mismatch=mismatch)
