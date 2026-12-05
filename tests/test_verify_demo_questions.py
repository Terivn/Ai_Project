"""Regression checks for the official demo gold set."""

import json
from pathlib import Path

from scripts.verify_demo_questions import ROOT, verify


def changed_demo(tmp_path: Path, edit) -> Path:
    rows = [json.loads(line) for line in (ROOT / "data/eval/demo_questions.jsonl").read_text(encoding="utf-8").splitlines()]
    edit(rows)
    path = tmp_path / "demo.jsonl"
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    return path


def test_official_demo_gold_is_valid():
    assert verify() == []


def test_wrong_gold_article_is_rejected(tmp_path):
    path = changed_demo(tmp_path, lambda rows: rows[0].update(gold_articles=["9999"]))
    assert any("d01: article 9999 absent" in error for error in verify(demo_path=path))


def test_wrong_snippet_is_rejected(tmp_path):
    path = changed_demo(tmp_path, lambda rows: rows[0].update(answer_contains=["không có trong điều luật này"]))
    assert any("d01: snippet not found" in error for error in verify(demo_path=path))


def test_duplicate_dev_question_is_rejected(tmp_path):
    dev = json.loads((ROOT / "data/eval/questions.jsonl").read_text(encoding="utf-8").splitlines()[0])["question"]
    path = changed_demo(tmp_path, lambda rows: rows[0].update(question=dev))
    assert any("d01: duplicates a dev question" in error for error in verify(demo_path=path))


def test_missing_schema_field_is_rejected(tmp_path):
    path = changed_demo(tmp_path, lambda rows: rows[0].pop("answerable"))
    assert any("d01: missing fields answerable" in error for error in verify(demo_path=path))
