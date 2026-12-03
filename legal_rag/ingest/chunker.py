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
from typing import Protocol

from ..text.normalize import sentence_split, word_count
from ..types import Chunk, LegalDocument
from .structure import Article, is_toc_like, parse_legal_structure, split_clauses

_WS = re.compile(r"\s+")


class TokenCounter(Protocol):
    """Minimum tokenizer surface needed by the token-budget chunker."""

    runtime_limit: int

    def count(self, text: str) -> int: ...

    def content_offsets(self, text: str) -> list[tuple[int, int]]: ...


class ChunkingError(ValueError):
    """A document cannot satisfy the configured chunking contract."""


def _validate_token_chunking(counter: TokenCounter, budget: int, overlap: int) -> None:
    if budget <= 0 or budget > counter.runtime_limit:
        raise ChunkingError(
            f"chunk_token_budget={budget} phải trong khoảng 1..{counter.runtime_limit}."
        )
    if overlap < 0 or overlap >= budget:
        raise ChunkingError(
            f"overlap_tokens={overlap} phải trong khoảng 0..{budget - 1}."
        )


def _token_split(
    text: str,
    *,
    header: str,
    counter: TokenCounter,
    token_budget: int,
    overlap_tokens: int,
) -> list[str]:
    """Split one unit by sentences, then by tokenizer ids when strictly needed.

    The budget is checked on ``header + body`` every time.  Overlap is carried
    only between hard-split pieces of this one unit, never by copying a prior
    clause into the next clause group.
    """
    def complete(body: str) -> str:
        return f"{header}\n{body}" if header else body

    if counter.count(complete(text)) <= token_budget:
        return [text]
    if counter.count(header) >= token_budget:
        raise ChunkingError(
            f"Context header cần {counter.count(header)} token, không còn chỗ trong budget {token_budget}."
        )

    pieces: list[str] = []
    for sentence in sentence_split(text):
        candidate = f"{pieces[-1]} {sentence}".strip() if pieces else sentence
        if pieces and counter.count(complete(candidate)) <= token_budget:
            pieces[-1] = candidate
        elif counter.count(complete(sentence)) <= token_budget:
            pieces.append(sentence)
        else:
            offsets = counter.content_offsets(sentence)
            start = 0
            while start < len(offsets):
                end = len(offsets)
                body = ""
                while end > start:
                    body = sentence[offsets[start][0] : offsets[end - 1][1]]
                    if body and counter.count(complete(body)) <= token_budget:
                        break
                    end -= 1
                if end == start or not body:
                    raise ChunkingError("Không thể tạo mảnh token hợp lệ trong ngân sách đã cấu hình.")
                pieces.append(body)
                if end == len(offsets):
                    break
                start = max(end - overlap_tokens, start + 1)
    return pieces


def _token_chunk_article(
    doc: LegalDocument,
    article: Article,
    *,
    min_chars: int,
    context_header: bool,
    start_order: int,
    counter: TokenCounter,
    token_budget: int,
    overlap_tokens: int,
) -> tuple[list[Chunk], Chunk | None]:
    """Create article chunks with the full retrieval text inside token budget."""
    body = article.text.strip()
    if not body or is_toc_like(body):
        return [], None
    base_id = f"{doc.doc_id}::a{article.number}"
    clauses = split_clauses(body)
    if not clauses:
        clauses = [("", body)]

    units: list[tuple[str, str]] = []
    for number, clause_text in clauses:
        clause_header = _header(doc, article, number) if context_header else ""
        for piece in _token_split(
            clause_text.strip(), header=clause_header, counter=counter,
            token_budget=token_budget, overlap_tokens=overlap_tokens,
        ):
            units.append((number, piece))

    groups: list[list[tuple[str, str]]] = []
    current: list[tuple[str, str]] = []
    for number, piece in units:
        candidate = current + [(number, piece)]
        labels = [n for n, _ in candidate if n]
        label = labels[0] if len(set(labels)) == 1 else f"{labels[0]}-{labels[-1]}" if labels else ""
        candidate_body = "\n".join(value for _, value in candidate)
        candidate_header = _header(doc, article, label) if context_header else ""
        if current and counter.count(f"{candidate_header}\n{candidate_body}" if candidate_header else candidate_body) > token_budget:
            groups.append(current)
            current = [(number, piece)]
        else:
            current = candidate
    if current:
        groups.append(current)

    chunks: list[Chunk] = []
    for idx, group in enumerate(groups):
        group_text = "\n".join(value for _, value in group).strip()
        # Token splitting can leave a legally meaningful short tail.  Unlike the
        # legacy character chunker, never discard it merely to meet a statistic.
        if not group_text:
            continue
        nums = list(dict.fromkeys(n for n, _ in group if n))
        label = nums[0] if len(nums) == 1 else f"{nums[0]}-{nums[-1]}" if nums else ""
        head = _header(doc, article, label) if context_header else ""
        text = f"{head}\n{group_text}" if head else group_text
        observed = counter.count(text)
        if observed > token_budget:
            raise ChunkingError(f"Chunk {base_id}::{idx} vượt budget {observed}>{token_budget} token.")
        chunks.append(Chunk(
            chunk_id=f"{base_id}::c{idx}", doc_id=doc.doc_id, text=text,
            raw_text=group_text, doc_title=doc.title, doc_number=doc.doc_number,
            doc_type=doc.doc_type, chapter=article.chapter, section=article.section,
            article_no=article.number, article_title=article.title, clause=label,
            parent_id=f"{base_id}::full", order=start_order + idx,
            char_start=article.char_start, char_end=article.char_end, source_url=doc.source_url,
            token_count=observed,
        ))
    parent_header = _header(doc, article)
    parent = Chunk(
        chunk_id=f"{base_id}::full", doc_id=doc.doc_id,
        text=f"{parent_header}\n{body}" if context_header else body, raw_text=body,
        doc_title=doc.title, doc_number=doc.doc_number, doc_type=doc.doc_type,
        chapter=article.chapter, section=article.section, article_no=article.number,
        article_title=article.title, order=start_order, char_start=article.char_start,
        char_end=article.char_end, source_url=doc.source_url,
        token_count=counter.count(f"{parent_header}\n{body}" if context_header else body),
    )
    return chunks, parent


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

    parent_text = f"{header}\n{body}" if context_header else body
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


def _token_fallback_chunks(
    doc: LegalDocument,
    *,
    min_chars: int,
    context_header: bool,
    counter: TokenCounter,
    token_budget: int,
    overlap_tokens: int,
) -> ChunkingResult:
    """Token-budget equivalent for documents without two recognized articles."""
    header = doc.title if context_header else ""
    text = doc.text.strip()
    pieces = _token_split(
        text, header=header, counter=counter, token_budget=token_budget,
        overlap_tokens=overlap_tokens,
    )
    chunks = [
        Chunk(
            chunk_id=f"{doc.doc_id}::seg{idx}", doc_id=doc.doc_id,
            text=f"{header}\n{piece}" if header else piece, raw_text=piece,
            doc_title=doc.title, doc_number=doc.doc_number, doc_type=doc.doc_type,
            order=idx, char_start=0, char_end=len(text), source_url=doc.source_url,
            token_count=counter.count(f"{header}\n{piece}" if header else piece),
        )
        for idx, piece in enumerate(pieces) if piece.strip()
    ]
    return ChunkingResult(
        chunks=chunks,
        stats={"articles": 0, "chunks": len(chunks), "parents": 0,
               "avg_chars": int(sum(len(c.text) for c in chunks) / max(1, len(chunks)))},
    )


def chunk_document(
    doc: LegalDocument,
    *,
    max_chars: int = 900,
    min_chars: int = 80,
    overlap_clauses: int = 1,
    context_header: bool = True,
    token_counter: TokenCounter | None = None,
    token_budget: int | None = None,
    overlap_tokens: int = 16,
) -> ChunkingResult:
    """Chia một văn bản thành chunk; tự chọn chiến lược theo cấu trúc."""
    if token_counter is not None and token_budget is not None:
        _validate_token_chunking(token_counter, token_budget, overlap_tokens)
    parsed = parse_legal_structure(doc.text)
    if not parsed.has_structure:
        if token_counter is not None and token_budget is not None:
            return _token_fallback_chunks(
                doc, min_chars=min_chars, context_header=context_header,
                counter=token_counter, token_budget=token_budget,
                overlap_tokens=overlap_tokens,
            )
        return _fallback_chunks(
            doc, max_chars=max_chars, min_chars=min_chars, context_header=context_header
        )

    chunks: list[Chunk] = []
    parents: dict[str, Chunk] = {}
    order = 0
    for article in parsed.articles:
        if token_counter is not None and token_budget is not None:
            art_chunks, parent = _token_chunk_article(
                doc, article, min_chars=min_chars, context_header=context_header,
                start_order=order, counter=token_counter, token_budget=token_budget,
                overlap_tokens=overlap_tokens,
            )
        else:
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
    token_counter: TokenCounter | None = None,
    token_budget: int | None = None,
    overlap_tokens: int = 16,
) -> ChunkingResult:
    out = ChunkingResult()
    for doc in docs:
        res = chunk_document(
            doc,
            max_chars=max_chars,
            min_chars=min_chars,
            overlap_clauses=overlap_clauses,
            context_header=context_header,
            token_counter=token_counter,
            token_budget=token_budget,
            overlap_tokens=overlap_tokens,
        )
        out.chunks.extend(res.chunks)
        out.parents.update(res.parents)
        out.stats[doc.doc_id] = res.stats.get("chunks", 0)
    out.stats["total_chunks"] = len(out.chunks)
    out.stats["total_parents"] = len(out.parents)
    return out
