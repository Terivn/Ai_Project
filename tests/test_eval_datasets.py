"""Kiểm thử #3 (W1-C3): 3 bộ câu hỏi khó đúng schema, có kiểm chứng, không trùng dev."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from legal_rag.eval.datasets import (
    article_texts,
    check_absent,
    load_jsonl,
    near_duplicates,
    validate_schema,
    verify_gold,
)
from legal_rag.eval.metrics import QuestionResult, aggregate, to_markdown
from legal_rag.generate.prompts import refusal_message

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "data" / "eval"
CHUNKS = ROOT / "data" / "corpus" / "chunks.jsonl"
SETS = {"ood_hard.jsonl": (False, "refuse", 25), "robustness.jsonl": (True, "answer", 15),
        "ambiguous.jsonl": (False, "clarify", 8)}

# #38 R-01: hành vi được chấm theo câu trả lời thực tế, không theo evidence_sufficient.
ANS = "Theo Điều 1 [1]: nội dung."
REF = refusal_message()


@pytest.mark.parametrize("name", sorted(SETS))
def test_set_schema_and_size(name):
    answerable, behavior, minimum = SETS[name]
    rows = load_jsonl(EVAL / name)
    assert len(rows) >= minimum
    assert validate_schema(rows, answerable=answerable, behavior=behavior) == []


def test_ood_has_at_least_five_per_group():
    cats = Counter(r["category"] for r in load_jsonl(EVAL / "ood_hard.jsonl"))
    for group in ("ngoai-corpus", "het-hieu-luc", "thieu-du-kien"):
        assert cats[group] >= 5, group


@pytest.mark.skipif(not CHUNKS.exists(), reason="cần data/corpus/chunks.jsonl")
def test_robustness_gold_and_snippets_exist_in_corpus():
    articles = article_texts(CHUNKS)
    rows = load_jsonl(EVAL / "robustness.jsonl")
    assert verify_gold(rows, articles) == []
    assert check_absent(load_jsonl(EVAL / "ood_hard.jsonl"), "\n".join(articles.values())) == []


def test_no_question_duplicates_dev_or_demo():
    reference = load_jsonl(EVAL / "questions.jsonl")
    if (EVAL / "demo_questions.jsonl").exists():
        reference += load_jsonl(EVAL / "demo_questions.jsonl")
    for name in SETS:
        assert near_duplicates(load_jsonl(EVAL / name), reference) == [], name


def test_validators_catch_bad_rows():
    bad = [{"id": "x", "question": "", "answerable": True, "expected_behavior": "maybe"}]
    errs = validate_schema(bad)
    assert any("thiếu trường" in e for e in errs)
    assert any("rỗng" in e for e in errs) and any("không hợp lệ" in e for e in errs)
    arts = {("d", "1"): "Người lao động được nghỉ 03 ngày."}
    rows = [{"id": "r", "answerable": True, "doc_id": "d", "gold_articles": ["1", "9"],
             "answer_contains": ["05 ngày"]}]
    errs = verify_gold(rows, arts)
    assert any("Điều 9" in e for e in errs) and any("05 ngày" in e for e in errs)
    assert check_absent([{"id": "o", "check_absent": ["đèn đỏ"]}], "đến đó") == []  # giữ dấu
    assert near_duplicates([{"id": "a", "question": "Tuổi kết hôn của nam?"}],
                           [{"id": "b", "question": "tuoi ket hon cua nam"}])


def test_behavior_reported_separately():
    rows = [
        QuestionResult(id="a", question="", answerable=True, expected_behavior="answer",
                       evidence_sufficient=True, metrics={"behavior_correct": 1.0}),
        QuestionResult(id="o", question="", answerable=False, expected_behavior="refuse",
                       evidence_sufficient=True, metrics={"behavior_correct": 0.0}),
        QuestionResult(id="m", question="", answerable=False, expected_behavior="clarify",
                       evidence_sufficient=False, metrics={"behavior_correct": 1.0}),
    ]
    report = aggregate(rows)
    assert report["behavior"] == {
        "answer": {"n": 1, "correct": 1, "accuracy": 1.0},
        "refuse": {"n": 1, "correct": 0, "accuracy": 0.0},
        "clarify": {"n": 1, "correct": 1, "accuracy": 1.0},
    }
    assert "Theo hành vi mong đợi" in to_markdown(report)


def test_r04_refusal_accuracy_khong_gop_cau_mo_ho():
    """Review #37 R-04: refusal_accuracy/correct_refusals chỉ tính câu expected_behavior=refuse."""
    rows = [
        QuestionResult(id="a", question="", category="tu-nhien", answerable=True, expected_behavior="answer",
                       evidence_sufficient=True, answer=ANS, metrics={"behavior_correct": 1.0}),
        QuestionResult(id="o1", question="", category="ngoai-corpus", answerable=False, expected_behavior="refuse",
                       evidence_sufficient=False, answer=REF, metrics={"behavior_correct": 1.0}),
        QuestionResult(id="o2", question="", category="ngoai-corpus", answerable=False, expected_behavior="refuse",
                       evidence_sufficient=True, answer=ANS, metrics={"behavior_correct": 0.0}),
        # Câu mơ hồ được trả lời thẳng: sai clarify, nhưng không được kéo refusal_accuracy xuống.
        QuestionResult(id="m1", question="", category="mo-ho", answerable=False, expected_behavior="clarify",
                       evidence_sufficient=True, answer=ANS, metrics={"behavior_correct": 0.0}),
        QuestionResult(id="m2", question="", category="mo-ho", answerable=False, expected_behavior="clarify",
                       evidence_sufficient=False, answer=REF, metrics={"behavior_correct": 1.0}),
    ]
    report = aggregate(rows)
    assert report["refusal"]["n_refuse"] == 2
    assert report["refusal"]["correct_refusals"] == 1
    assert report["refusal"]["refusal_accuracy"] == 0.5
    assert report["behavior"]["refuse"] == {"n": 2, "correct": 1, "accuracy": 0.5}
    assert report["behavior"]["clarify"] == {"n": 2, "correct": 1, "accuracy": 0.5}
    assert "refusal_accuracy" not in report["by_category"]["mo-ho"]
    assert report["by_category"]["ngoai-corpus"]["refusal_accuracy"] == 0.5
    assert report["n_unanswerable"] == 4  # số câu answerable=False giữ nguyên ý nghĩa cũ


def test_r04_bo_cu_khong_co_expected_behavior_van_tinh_nhu_truoc():
    rows = [
        QuestionResult(id="q", question="", answerable=True, evidence_sufficient=True, answer=ANS),
        QuestionResult(id="u1", question="", answerable=False, evidence_sufficient=False, answer=REF),
        QuestionResult(id="u2", question="", answerable=False, evidence_sufficient=True, answer=ANS),
    ]
    report = aggregate(rows)
    assert report["refusal"]["n_refuse"] == 2
    assert report["refusal"]["correct_refusals"] == 1
    assert report["refusal"]["refusal_accuracy"] == 0.5
