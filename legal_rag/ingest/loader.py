"""Nạp văn bản thô từ nhiều định dạng.

Hỗ trợ: ``.txt/.md``, ``.html/.htm``, ``.pdf`` (pypdf), ``.docx`` (đọc trực
tiếp XML, không cần python-docx) và ``.jsonl`` (mỗi dòng một document đã có
metadata). Với PDF/DOCX/HTML, văn bản được chuẩn hoá bằng
``clean_legal_text`` trước khi phân tích cấu trúc.
"""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path
from typing import Iterable

from ..text.html import html_to_text, looks_like_html
from ..text.normalize import clean_legal_text
from ..types import LegalDocument
from .metadata import extract_metadata

SUPPORTED_EXTENSIONS = {".txt", ".md", ".html", ".htm", ".pdf", ".docx", ".jsonl", ".json"}


def read_text_file(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "cp1258", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - phụ thuộc môi trường
        raise RuntimeError("Cần cài pypdf để đọc PDF: pip install pypdf") from exc
    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            pages.append("")
    return "\f".join(pages)


def read_docx(path: Path) -> str:
    """Đọc text từ DOCX mà không cần python-docx."""
    with zipfile.ZipFile(path) as zf:
        xml = zf.read("word/document.xml").decode("utf-8", errors="replace")
    xml = re.sub(r"</w:p>", "\n", xml)
    xml = re.sub(r"<w:tab[^>]*/>", " | ", xml)
    text = re.sub(r"<[^>]+>", "", xml)
    from html import unescape

    return unescape(text)


def load_file(path: Path) -> LegalDocument:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        text = read_pdf(path)
    elif suffix == ".docx":
        text = read_docx(path)
    else:
        text = read_text_file(path)

    if suffix in {".html", ".htm"} or looks_like_html(text[:2000]):
        text = html_to_text(text)

    text = clean_legal_text(text, repeated_edges=suffix == ".pdf")
    title_guess = path.stem.replace("-", " ").replace("_", " ").strip()
    doc = extract_metadata(text, fallback_title="", extra={"file": str(path)})
    if not doc.title or doc.title == doc.doc_id:
        doc.title = title_guess.title()
        doc.doc_id = extract_metadata(
            text, fallback_title=title_guess, extra={"file": str(path)}
        ).doc_id
    return doc


def load_jsonl(path: Path) -> list[LegalDocument]:
    docs: list[LegalDocument] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            text = rec.get("text") or rec.get("content") or rec.get("doc_content") or ""
            if not text:
                continue
            meta = rec.get("metadata") or {}
            title = rec.get("title") or meta.get("DocName") or meta.get("title") or ""
            doc_number = (
                rec.get("doc_number")
                or meta.get("DocIdentity")
                or meta.get("number")
                or ""
            )
            if not rec.get("preprocessed"):
                text = clean_legal_text(text, repeated_edges=False)
            doc = LegalDocument(
                doc_id=rec.get("doc_id") or "",
                title=title,
                doc_number=doc_number,
                doc_type=rec.get("doc_type") or meta.get("type") or "",
                issuer=rec.get("issuer") or meta.get("OrganName") or "",
                issue_date=rec.get("issue_date") or str(meta.get("IssueDate") or "")[:10],
                effective_date=rec.get("effective_date") or "",
                source_url=rec.get("source_url") or "",
                text=text,
                metadata=meta,
            )
            if not doc.doc_id:
                from .metadata import make_doc_id

                doc.doc_id = make_doc_id(doc.doc_number, doc.title, path.stem)
            docs.append(doc)
    return docs


def load_documents(paths: Iterable[str | Path]) -> list[LegalDocument]:
    docs: list[LegalDocument] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            files = sorted(
                p for p in path.rglob("*") if p.suffix.lower() in SUPPORTED_EXTENSIONS
            )
            for f in files:
                docs.extend(_load_one(f))
        elif path.is_file():
            docs.extend(_load_one(path))
        else:
            raise FileNotFoundError(path)
    # Loại trùng theo doc_id (giữ bản đầu tiên).
    seen: set[str] = set()
    unique: list[LegalDocument] = []
    for d in docs:
        key = d.doc_id
        if key in seen:
            key = f"{key}-{len(seen)}"
            d.doc_id = key
        seen.add(key)
        unique.append(d)
    return unique


def _load_one(path: Path) -> list[LegalDocument]:
    if path.suffix.lower() in {".jsonl"}:
        return load_jsonl(path)
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            tmp = path.with_suffix(".jsonl")
            with tmp.open("w", encoding="utf-8") as fh:
                for rec in data:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            return load_jsonl(tmp)
        return []
    return [load_file(path)]
