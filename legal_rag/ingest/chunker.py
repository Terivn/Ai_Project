"""Chia văn bản pháp luật thành các chunk theo cấu trúc Điều/Khoản.

Chiến lược "structure-aware, small-to-big":

* Đơn vị truy hồi là **Điều** (hoặc một nhóm Khoản của Điều dài).
* Mỗi chunk được gắn header ngữ cảnh (tên văn bản, Chương, Điều) để embedding
  và BM25 không mất ngữ cảnh pháp lý.
* Điều dài được lưu thêm bản "parent" đầy đủ; khi trả lời có thể mở rộng
  chunk đã truy hồi thành toàn bộ Điều (``expand_parent``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..text.normalize import sentence_split, word_count
from ..types import Chunk, LegalDocument
from .structure import Article, is_toc_like, parse_legal_structure, split_clauses

_WS = re.compile(r"\s+")


@dataclass
class ChunkingResult:
    chunks: list[Chunk] = field(default_factory=list)
    parents: dict[str, Chunk] = field(default_factory=dict)
    stats: dict[str, int] = field(default_factory=dict)


def _header(doc: LegalDocument, article: Article, clause: str = "") -> str:
    parts = [doc.title or doc.doc_id]
    if article.chapter:
        parts.append(article.chapter)
    head = f"Điều {article.number}"
    if article.title:
        head += f". {article.title}"
    parts.append(head)
    if clause:
        parts.append(f"Khoản {clause}")
    return " | ".join(parts)


def _split_long_text(text: str, max_chars: int) -> list[str]:
    """Cắt một đoạn quá dài theo câu, đảm bảo không vượt quá max_chars nhiều."""
    if len(text) <= max_chars:
        return [text]
    pieces: list[str] = []
    buf = ""
    for sent in sentence_split(text):
        if len(sent) > max_chars:
            # Câu quá dài (hiếm): cắt cứng theo khoảng trắng.
            while len(sent) > max_chars:
                cut = sent[:max_chars].rfind(" ")
                cut = cut if cut > max_chars // 2 else max_chars
                if buf:
                    pieces.append(buf.strip())
                    buf = ""
                pieces.append(sent[:cut].strip())
                sent = sent[cut:].strip()
            if sent:
                buf = (buf + " " + sent).strip()
        elif buf and len(buf) + len(sent) + 1 > max_chars:
            pieces.append(buf.strip())
            buf = sent
        else:
            buf = (buf + " " + sent).strip()
    if buf:
        pieces.append(buf.strip())
    return [p for p in pieces if p]


def _chunk_article(
    doc: LegalDocument,
    article: Article,
    *,
    max_chars: int,
    min_chars: int,
    overlap_clauses: int,
    context_header: bool,
    start_order: int,
) -> tuple[list[Chunk], Chunk | None]:
    body = article.text.strip()
    if not body or is_toc_like(body):
        return [], None

    header = _header(doc, article)
    base_id = f"{doc.doc_id}::a{article.number}"
    chunks: list[Chunk] = []

    if len(body) <= max_chars:
        text = f"{header}\n{body}" if context_header else body
        chunks.append(
            Chunk(
                chunk_id=f"{base_id}::c0",
                doc_id=doc.doc_id,
                text=text,
                raw_text=body,
                doc_title=doc.title,
                doc_number=doc.doc_number,
                doc_type=doc.doc_type,
                chapter=article.chapter,
                section=article.section,
                article_no=article.number,
                article_title=article.title,
                parent_id=f"{base_id}::full",
                order=start_order,
                char_start=article.char_start,
                char_end=article.char_end,
                source_url=doc.source_url,
            )
        )
        return chunks, None

    # Điều dài → nhóm các khoản.
    clauses = split_clauses(body)
    units: list[tuple[str, str]] = []
    for num, ctext in clauses:
        if len(ctext) > max_chars:
            for piece in _split_long_text(ctext, max_chars):
                units.append((num, piece))
        else:
            units.append((num, ctext))

    groups: list[list[tuple[str, str]]] = []
    current: list[tuple[str, str]] = []
    size = 0
    for num, ctext in units:
        add = len(ctext) + 1
        if current and size + add > max_chars:
            groups.append(current)
            # overlap: giữ lại một số khoản cuối để không mất ngữ cảnh.
            keep = current[-overlap_clauses:] if overlap_clauses > 0 else []
            current = list(keep)
            size = sum(len(t) + 1 for _, t in current)
        current.append((num, ctext))
        size += add
    if current:
        groups.append(current)

    # Gộp nhóm quá nhỏ vào nhóm trước để tránh chunk vụn.
    merged: list[list[tuple[str, str]]] = []
    for g in groups:
        g_text = "\n".join(t for _, t in g)
        if merged and len(g_text) < min_chars:
            prev_text = "\n".join(t for _, t in merged[-1])
            if len(prev_text) + len(g_text) <= max_chars * 1.15:
                merged[-1].extend(g)
                continue
        merged.append(g)

    for idx, group in enumerate(merged):
        clause_nums = [n for n, _ in group if n]
        clause_label = ""
        if clause_nums:
            uniq = list(dict.fromkeys(clause_nums))
            clause_label = uniq[0] if len(uniq) == 1 else f"{uniq[0]}-{uniq[-1]}"
        group_text = "\n".join(t for _, t in group).strip()
        if len(group_text) < 20:
            continue
        head = _header(doc, article, clause_label) if context_header else ""
        text = f"{head}\n{group_text}" if head else group_text
        chunks.append(
            Chunk(
                chunk_id=f"{base_id}::c{idx}",
                doc_id=doc.doc_id,
                text=text,
                raw_text=group_text,
                doc_title=doc.title,
                doc_number=doc.doc_number,
                doc_type=doc.doc_type,
                chapter=article.chapter,
                section=article.section,
                article_no=article.number,
                article_title=article.title,
                clause=clause_label,
                parent_id=f"{base_id}::full",
                order=start_order + idx,
                char_start=article.char_start,
                char_end=article.char_end,
                source_url=doc.source_url,
            )
        )

    parent_text = f"{header}\n{body[:6000]}" if context_header else body[:6000]
    parent = Chunk(
        chunk_id=f"{base_id}::full",
        doc_id=doc.doc_id,
        text=parent_text,
        raw_text=body,
        doc_title=doc.title,
        doc_number=doc.doc_number,
        doc_type=doc.doc_type,
        chapter=article.chapter,
        section=article.section,
        article_no=article.number,
        article_title=article.title,
        parent_id="",
        order=start_order,
        char_start=article.char_start,
        char_end=article.char_end,
        source_url=doc.source_url,
    )
    return chunks, parent


def _fallback_chunks(
    doc: LegalDocument,
    *,
    max_chars: int,
    min_chars: int,
    context_header: bool,
) -> ChunkingResult:
    """Chia theo đoạn khi văn bản không có cấu trúc Điều (công văn, biểu mẫu)."""
    text = doc.text.strip()
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[Chunk] = []
    buf = ""
    idx = 0

    def flush() -> None:
        nonlocal buf, idx
        if len(buf.strip()) < 20:
            buf = ""
            return
        body = buf.strip()
        head = doc.title if context_header else ""
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}::seg{idx}",
                doc_id=doc.doc_id,
                text=f"{head}\n{body}" if head else body,
                raw_text=body,
                doc_title=doc.title,
                doc_number=doc.doc_number,
                doc_type=doc.doc_type,
                order=idx,
                char_start=0,
                char_end=len(text),
                source_url=doc.source_url,
            )
        )
        idx += 1
        buf = ""

    for para in paragraphs:
        if len(para) > max_chars:
            flush()
            for piece in _split_long_text(para, max_chars):
                buf = piece
                flush()
            continue
        if buf and len(buf) + len(para) + 2 > max_chars:
            flush()
        buf = (buf + "\n\n" + para).strip()
    flush()
    stats = {
        "articles": 0,
        "chunks": len(chunks),
        "parents": 0,
        "avg_chars": int(sum(len(c.text) for c in chunks) / max(1, len(chunks))),
    }
    return ChunkingResult(chunks=chunks, parents={}, stats=stats)


def chunk_document(
    doc: LegalDocument,
    *,
    max_chars: int = 900,
    min_chars: int = 80,
    overlap_clauses: int = 1,
    context_header: bool = True,
) -> ChunkingResult:
    """Chia một văn bản thành chunk; tự chọn chiến lược theo cấu trúc."""
    parsed = parse_legal_structure(doc.text)
    if not parsed.has_structure:
        return _fallback_chunks(
            doc, max_chars=max_chars, min_chars=min_chars, context_header=context_header
        )

    chunks: list[Chunk] = []
    parents: dict[str, Chunk] = {}
    order = 0
    for article in parsed.articles:
        art_chunks, parent = _chunk_article(
            doc,
            article,
            max_chars=max_chars,
            min_chars=min_chars,
            overlap_clauses=overlap_clauses,
            context_header=context_header,
            start_order=order,
        )
        chunks.extend(art_chunks)
        order += len(art_chunks)
        if parent:
            parents[parent.chunk_id] = parent
    stats = {
        "articles": len(parsed.articles),
        "chapters": len(parsed.chapters),
        "chunks": len(chunks),
        "parents": len(parents),
        "avg_chars": int(sum(len(c.text) for c in chunks) / max(1, len(chunks))),
        "avg_words": int(sum(word_count(c.raw_text) for c in chunks) / max(1, len(chunks))),
    }
    return ChunkingResult(chunks=chunks, parents=parents, stats=stats)


def chunk_documents(
    docs: list[LegalDocument],
    *,
    max_chars: int = 900,
    min_chars: int = 80,
    overlap_clauses: int = 1,
    context_header: bool = True,
) -> ChunkingResult:
    out = ChunkingResult()
    for doc in docs:
        res = chunk_document(
            doc,
            max_chars=max_chars,
            min_chars=min_chars,
            overlap_clauses=overlap_clauses,
            context_header=context_header,
        )
        out.chunks.extend(res.chunks)
        out.parents.update(res.parents)
        out.stats[doc.doc_id] = res.stats.get("chunks", 0)
    out.stats["total_chunks"] = len(out.chunks)
    out.stats["total_parents"] = len(out.parents)
    return out
