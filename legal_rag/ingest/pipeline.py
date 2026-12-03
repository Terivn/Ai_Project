"""Pipeline nạp dữ liệu: văn bản thô → documents.jsonl + chunks.jsonl."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ..config import Settings
from ..types import Chunk, LegalDocument
from .chunker import ChunkingResult, chunk_documents
from .loader import load_documents
from .token_counter import load_sentence_transformer_token_counter


@dataclass
class IngestReport:
    documents: int
    chunks: int
    parents: int
    skipped: int
    per_document: list[dict]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def read_chunks(path: Path) -> list[Chunk]:
    return [Chunk.from_dict(r) for r in read_jsonl(path)]


def read_documents(path: Path) -> list[LegalDocument]:
    docs: list[LegalDocument] = []
    for r in read_jsonl(path):
        docs.append(
            LegalDocument(
                doc_id=r["doc_id"],
                title=r.get("title", ""),
                doc_number=r.get("doc_number", ""),
                doc_type=r.get("doc_type", ""),
                issuer=r.get("issuer", ""),
                issue_date=r.get("issue_date", ""),
                effective_date=r.get("effective_date", ""),
                source_url=r.get("source_url", ""),
                text="",  # không cần nạp toàn văn khi phục vụ
                metadata=r.get("metadata", {}),
            )
        )
    return docs


def read_parents(path: Path) -> dict[str, Chunk]:
    return {r["chunk_id"]: Chunk.from_dict(r) for r in read_jsonl(path)}


def ingest(
    paths: list[str | Path],
    settings: Settings,
    *,
    limit: int | None = None,
    token_counter=None,
) -> tuple[list[LegalDocument], ChunkingResult, IngestReport]:
    settings.ensure_dirs()
    docs = load_documents(paths)
    if limit:
        docs = docs[:limit]

    valid: list[LegalDocument] = []
    skipped = 0
    for doc in docs:
        if not doc.text or len(doc.text.strip()) < 120:
            skipped += 1
            continue
        valid.append(doc)

    if token_counter is None and settings.embedder.lower() != "hashing":
        token_counter = load_sentence_transformer_token_counter(
            settings.st_model, revision=settings.chunk_tokenizer_revision or None
        )
    if token_counter is not None and settings.chunk_token_budget > token_counter.runtime_limit:
        raise ValueError(
            "chunk_token_budget vượt giới hạn tokenizer/model "
            f"({settings.chunk_token_budget}>{token_counter.runtime_limit})."
        )
    result = chunk_documents(
        valid,
        max_chars=settings.chunk_max_chars,
        min_chars=settings.chunk_min_chars,
        overlap_clauses=settings.chunk_overlap_clauses,
        context_header=settings.context_header,
        token_counter=token_counter,
        token_budget=settings.chunk_token_budget,
        overlap_tokens=settings.chunk_overlap_tokens,
    )

    per_doc: list[dict] = []
    by_doc: dict[str, int] = {}
    articles_by_doc: dict[str, set[str]] = {}
    for c in result.chunks:
        by_doc[c.doc_id] = by_doc.get(c.doc_id, 0) + 1
        if c.article_no:
            articles_by_doc.setdefault(c.doc_id, set()).add(c.article_no)
    for doc in valid:
        per_doc.append(
            {
                "doc_id": doc.doc_id,
                "title": doc.title,
                "doc_number": doc.doc_number,
                "doc_type": doc.doc_type,
                "chars": len(doc.text),
                "chunks": by_doc.get(doc.doc_id, 0),
                "articles": len(articles_by_doc.get(doc.doc_id, ())),
            }
        )

    _write_jsonl(
        settings.documents_path,
        [
            {
                "doc_id": d.doc_id,
                "title": d.title,
                "doc_number": d.doc_number,
                "doc_type": d.doc_type,
                "issuer": d.issuer,
                "issue_date": d.issue_date,
                "effective_date": d.effective_date,
                "source_url": d.source_url,
                "chars": len(d.text),
                "metadata": d.metadata,
            }
            for d in valid
        ],
    )
    _write_jsonl(settings.chunks_path, [c.to_dict() for c in result.chunks])
    _write_jsonl(settings.parents_path, [c.to_dict() for c in result.parents.values()])

    report = IngestReport(
        documents=len(valid),
        chunks=len(result.chunks),
        parents=len(result.parents),
        skipped=skipped,
        per_document=per_doc,
    )
    return valid, result, report
