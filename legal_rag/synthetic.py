"""Sinh dữ liệu truy vấn tổng hợp cho miền pháp luật tiếng Việt.

Ý tưởng lấy từ nghiên cứu truy hồi văn bản pháp luật Việt Nam với dữ liệu
tổng hợp (arXiv:2412.00657): khi thiếu cặp (câu hỏi, điều luật) do con người
gán nhãn, có thể sinh truy vấn từ chính cấu trúc của văn bản — tiêu đề Điều,
các con số/thời hạn trong khoản — rồi dùng chúng để:

* mở rộng chỉ mục (doc2query, thêm truy vấn vào văn bản được embed);
* tạo cặp huấn luyện cho embedding (xem ``scripts/finetune_embedder.py``);
* kiểm tra nhanh độ phủ truy hồi trên toàn corpus.

Sinh dữ liệu ở đây là **rule-based, offline** (không cần LLM/API key), nên có
thể chạy lặp lại và tái lập kết quả.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .types import Chunk

_NUMERIC = re.compile(
    r"(?P<num>\d[\d\.,]*)\s*(?P<unit>ngày|tháng|năm|tuần|giờ|%|tuổi|đồng|triệu|tỷ)",
    re.IGNORECASE,
)

# Tiêu đề Điều thường bắt đầu bằng các cụm này → chọn mẫu câu hỏi phù hợp.
_TITLE_TEMPLATES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"^điều kiện\b", re.IGNORECASE), "{title} là gì?"),
    (re.compile(r"^đối tượng\b", re.IGNORECASE), "Những đối tượng nào {tail}?"),
    (re.compile(r"^các trường hợp\b", re.IGNORECASE), "Các trường hợp nào {tail}?"),
    (re.compile(r"^thời hạn\b|^thời gian\b|^thời hiệu\b", re.IGNORECASE), "{title} là bao lâu?"),
    (re.compile(r"^mức\b", re.IGNORECASE), "{title} là bao nhiêu?"),
    (re.compile(r"^quyền\b|^nghĩa vụ\b", re.IGNORECASE), "{title} gồm những gì?"),
]

def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def _title_variants(title: str) -> list[str]:
    title = _clean(title)
    if not title:
        return []
    lowered = title[0].lower() + title[1:]
    out: list[str] = []
    for pattern, template in _TITLE_TEMPLATES:
        if pattern.search(title):
            tail = lowered
            for prefix in ("đối tượng ", "các trường hợp ", "những "):
                if tail.startswith(prefix):
                    tail = tail[len(prefix) :]
            out.append(template.format(title=lowered, tail=tail))
            break
    out.append(f"{lowered} được quy định như thế nào?")
    out.append(f"Theo quy định pháp luật, {lowered} là gì?")
    return out


def _numeric_variants(chunk: Chunk) -> list[str]:
    """Câu hỏi số liệu: "… bao nhiêu ngày/tháng/năm/%?" """
    body = _clean(chunk.raw_text or chunk.text)
    title = _clean(chunk.article_title)
    if not body or not title:
        return []
    out: list[str] = []
    seen_units: set[str] = set()
    for m in _NUMERIC.finditer(body):
        unit = m.group("unit").lower()
        if unit in seen_units:
            continue
        seen_units.add(unit)
        subject = title[0].lower() + title[1:]
        out.append(f"{subject} là bao nhiêu {unit}?")
        if len(out) >= 2:
            break
    return out


def _keyword_variant(chunk: Chunk) -> list[str]:
    """Truy vấn ngắn kiểu người dùng gõ nhanh (2-5 từ khoá)."""
    from .text.tokenizer import content_terms

    terms = content_terms(chunk.article_title)
    if len(terms) < 2:
        terms = content_terms(chunk.text)[:6]
    if not terms:
        return []
    return [" ".join(terms[:4])]


def generate_for_chunk(
    chunk: Chunk, *, per_chunk: int = 3, include_short: bool = True
) -> list[str]:
    """Sinh tối đa ``per_chunk`` truy vấn cho một chunk."""
    candidates: list[str] = []
    candidates.extend(_title_variants(chunk.article_title))
    candidates.extend(_numeric_variants(chunk))
    if include_short:
        candidates.extend(_keyword_variant(chunk))

    out: list[str] = []
    seen: set[str] = set()
    for q in candidates:
        q = _clean(q)
        key = q.lower()
        if not q or key in seen or len(q) < 12 or len(q) > 180:
            continue
        seen.add(key)
        out.append(q)
        if len(out) >= per_chunk:
            break
    return out


def generate_dataset(
    chunks_path: str | Path,
    *,
    per_chunk: int = 3,
    include_short: bool = True,
) -> list[dict]:
    """Sinh danh sách bản ghi truy vấn tổng hợp từ ``chunks.jsonl``."""
    rows: list[dict] = []
    with Path(chunks_path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            chunk = Chunk.from_dict(json.loads(line))
            queries = generate_for_chunk(
                chunk, per_chunk=per_chunk, include_short=include_short
            )
            for q in queries:
                rows.append(
                    {
                        "chunk_id": chunk.chunk_id,
                        "doc_id": chunk.doc_id,
                        "article_no": chunk.article_no,
                        "article_title": chunk.article_title,
                        "query": q,
                    }
                )
    return rows


def write_dataset(
    rows: list[dict],
    out_path: str | Path,
    *,
    doc2query_path: str | Path | None = None,
) -> None:
    """Ghi truy vấn tổng hợp; tuỳ chọn ghi luôn định dạng doc2query."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    if doc2query_path:
        by_chunk: dict[str, list[str]] = {}
        for row in rows:
            bucket = by_chunk.setdefault(row["chunk_id"], [])
            if len(bucket) < 3:
                bucket.append(row["query"])
        target = Path(doc2query_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as fh:
            for chunk_id, queries in by_chunk.items():
                fh.write(
                    json.dumps({"chunk_id": chunk_id, "queries": queries}, ensure_ascii=False)
                    + "\n"
                )


def load_doc2query(path: str | Path) -> dict[str, list[str]]:
    """Đọc ``doc2query.jsonl`` → ``{chunk_id: [truy vấn]}`` cho ``build-index``."""
    target = Path(path)
    if not target.exists():
        return {}
    out: dict[str, list[str]] = {}
    with target.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            chunk_id = rec.get("chunk_id")
            if chunk_id:
                out[chunk_id] = list(rec.get("queries") or [])
    return out


def build_training_pairs(
    queries_path: str | Path, chunks_path: str | Path
) -> list[dict]:
    """Ghép truy vấn tổng hợp với văn bản chunk → cặp huấn luyện embedding."""
    texts: dict[str, str] = {}
    with Path(chunks_path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            chunk = Chunk.from_dict(json.loads(line))
            texts[chunk.chunk_id] = chunk.text

    pairs: list[dict] = []
    with Path(queries_path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            positive = texts.get(rec.get("chunk_id", ""))
            if positive:
                pairs.append({"anchor": rec["query"], "positive": positive})
    return pairs
