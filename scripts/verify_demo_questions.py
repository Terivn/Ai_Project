"""Verify demo questions against the source laws and the existing dev set."""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from legal_rag.ingest.loader import load_documents  # noqa: E402
from legal_rag.ingest.structure import parse_legal_structure  # noqa: E402

FIELDS = {
    "id", "question", "doc_id", "gold_articles", "answer_contains",
    "category", "expected_behavior", "demo_note", "answerable",
}
EXPECTED_CATEGORIES = {
    "single": 8,
    "multi-article": 2,
    "hard-ood": 1,
    "in-domain-unanswerable": 1,
    "no-diacritics": 1,
    "ambiguous": 1,
}


def normalize(text: str) -> str:
    """Normalize Unicode, whitespace, case and accents for duplicate checks."""
    text = unicodedata.normalize("NFKC", text).casefold().replace("đ", "d")
    text = "".join(
        char for char in unicodedata.normalize("NFD", text)
        if unicodedata.category(char) != "Mn"
    )
    return " ".join(text.split())


def normalize_evidence(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def read_jsonl(path: Path, errors: list[str]) -> list[dict]:
    rows = []
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except OSError as exc:
        errors.append(f"{path}: {exc}")
        return rows
    for number, line in enumerate(lines, 1):
        if not line.strip():
            errors.append(f"line {number}: empty JSONL line")
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"line {number}: invalid JSON: {exc.msg}")
            continue
        if not isinstance(row, dict):
            errors.append(f"line {number}: expected JSON object")
            continue
        rows.append(row)
    return rows


def verify(
    demo_path: Path = ROOT / "data/eval/demo_questions.jsonl",
    dev_path: Path = ROOT / "data/eval/questions.jsonl",
    source_path: Path = ROOT / "data/raw/documents.jsonl",
) -> list[str]:
    errors: list[str] = []
    rows = read_jsonl(demo_path, errors)
    dev_rows = read_jsonl(dev_path, errors)
    if not 12 <= len(rows) <= 15:
        errors.append(f"dataset: expected 12–15 questions, found {len(rows)}")

    articles: dict[tuple[str, str], str] = {}
    docs = load_documents([source_path])
    for doc in docs:
        for article in parse_legal_structure(doc.text).articles:
            articles[(doc.doc_id, article.number)] = article.text

    dev_questions = {normalize(row["question"]) for row in dev_rows if isinstance(row.get("question"), str)}
    seen_ids: set[str] = set()
    seen_questions: set[str] = set()
    categories: Counter[str] = Counter()
    single_docs: set[str] = set()
    numeric_answerable = 0

    for position, row in enumerate(rows, 1):
        label = str(row.get("id", f"line {position}"))
        missing = FIELDS - row.keys()
        if missing:
            errors.append(f"{label}: missing fields {', '.join(sorted(missing))}")
            continue
        if row.keys() - FIELDS:
            errors.append(f"{label}: unexpected fields {', '.join(sorted(row.keys() - FIELDS))}")
        for field in ("id", "question", "doc_id", "category", "expected_behavior", "demo_note"):
            if not isinstance(row[field], str):
                errors.append(f"{label}: {field} must be a string")
        for field in ("gold_articles", "answer_contains"):
            if not isinstance(row[field], list) or not all(isinstance(item, str) and item.strip() for item in row[field]):
                errors.append(f"{label}: {field} must be a list of nonempty strings")
        if not isinstance(row["answerable"], bool):
            errors.append(f"{label}: answerable must be boolean")
        if (any(not isinstance(row[field], str) for field in ("id", "question", "doc_id", "category", "expected_behavior", "demo_note"))
                or any(not isinstance(row[field], list) or not all(isinstance(item, str) and item.strip() for item in row[field]) for field in ("gold_articles", "answer_contains"))
                or not isinstance(row["answerable"], bool)):
            continue

        if row["id"] != f"d{position:02d}" or row["id"] in seen_ids:
            errors.append(f"{label}: expected unique ID d{position:02d}")
        seen_ids.add(row["id"])
        question = normalize(row["question"])
        if not question or question in seen_questions:
            errors.append(f"{label}: empty or duplicate demo question")
        if question in dev_questions:
            errors.append(f"{label}: duplicates a dev question")
        seen_questions.add(question)
        if not row["demo_note"].strip():
            errors.append(f"{label}: demo_note is empty")
        category = row["category"]
        categories[category] += 1
        if category not in EXPECTED_CATEGORIES:
            errors.append(f"{label}: unknown category {category}")
        if position <= 6 and not row["answerable"]:
            errors.append(f"{label}: first six questions must be answerable")

        gold = row["gold_articles"]
        snippets = row["answer_contains"]
        if len(gold) != len(set(gold)):
            errors.append(f"{label}: duplicate gold article")
        if row["answerable"]:
            if row["expected_behavior"] != "answer" or not row["doc_id"] or not gold or not snippets:
                errors.append(f"{label}: answerable question needs answer behavior, doc, gold and evidence")
            if category == "single":
                single_docs.add(row["doc_id"])
            if category == "multi-article" and len(gold) != 2:
                errors.append(f"{label}: multi-article needs exactly two articles")
            if category in {"single", "no-diacritics"} and len(gold) != 1:
                errors.append(f"{label}: category needs exactly one article")
            if any(re.search(r"\d", snippet) for snippet in snippets):
                numeric_answerable += 1
            for article_no in gold:
                if not isinstance(article_no, str):
                    errors.append(f"{label}: gold article number must be a string")
                    continue
                text = articles.get((row["doc_id"], article_no))
                if text is None:
                    errors.append(f"{label}: article {article_no} absent from {row['doc_id']}")
                    continue
                if not any(normalize_evidence(snippet) in normalize_evidence(text) for snippet in snippets if isinstance(snippet, str)):
                    errors.append(f"{label}: article {article_no} has no matching snippet")
            for snippet in snippets:
                if isinstance(snippet, str) and not any(
                    normalize_evidence(snippet) in normalize_evidence(articles.get((row["doc_id"], article_no), ""))
                    for article_no in gold if isinstance(article_no, str)
                ):
                    errors.append(f"{label}: snippet not found in gold articles: {snippet}")
        elif row["expected_behavior"] not in {"refuse", "clarify"} or gold or snippets or row["doc_id"]:
            errors.append(f"{label}: unanswerable question needs empty gold, snippets and doc_id")
        if category == "ambiguous" and row["expected_behavior"] != "clarify":
            errors.append(f"{label}: ambiguous question must clarify")
        if category in {"hard-ood", "in-domain-unanswerable"} and row["expected_behavior"] != "refuse":
            errors.append(f"{label}: unsupported question must refuse")
        if category == "no-diacritics" and any(unicodedata.category(c) == "Mn" for c in unicodedata.normalize("NFD", row["question"])):
            errors.append(f"{label}: question contains diacritics")

    for category, expected in EXPECTED_CATEGORIES.items():
        if categories[category] != expected:
            errors.append(f"dataset: {category} needs {expected}, found {categories[category]}")
    if len(single_docs) != 7:
        errors.append(f"dataset: eight single questions must cover seven laws, found {len(single_docs)}")
    if numeric_answerable < 2:
        errors.append(f"dataset: at least two answerable questions need numeric evidence, found {numeric_answerable}")
    return errors


def main() -> int:
    errors = verify()
    if errors:
        for error in errors:
            print(f"FAIL: {error}")
        return 1
    print("PASS: demo questions; 7 laws; 2 multi-article; gold snippets verified against source articles; no dev duplicates.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
