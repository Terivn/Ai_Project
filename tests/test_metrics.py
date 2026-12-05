"""Kiểm thử các thước đo đánh giá truy hồi và câu trả lời."""

import math

import pytest

from legal_rag.eval.metrics import (
    QuestionResult,
    aggregate,
    article_key,
    citation_scores,
    contains_snippets,
    full_recall_at_k,
    hit_at_1,
    ndcg_at_k,
    percentile,
    recall_at_k,
    reciprocal_rank,
    to_markdown,
)


def test_recall_mrr_ndcg_and_hit_at_1():
    ranked = [("d", "1"), ("d", "2"), ("d", "2"), ("e", "3")]
    gold = {("d", "2"), ("e", "3")}
    assert recall_at_k(ranked, gold, 1) == 0.0
    assert recall_at_k(ranked, gold, 2) == 1.0
    assert full_recall_at_k(ranked, gold, 4) == 1.0
    assert reciprocal_rank(ranked, gold, 10) == pytest.approx(0.5)
    expected_ndcg = (1 / math.log2(3) + 0.5) / (1 + 1 / math.log2(3))
    assert ndcg_at_k(ranked, gold, 10) == pytest.approx(expected_ndcg)
    assert hit_at_1(ranked, gold) == 0.0
    assert hit_at_1([("d", "2")], gold) == 1.0


def test_article_key_normalises_input():
    assert article_key("doc", " 12A ") == ("doc", "12a")
    assert article_key("", None) == ("", "")


def test_citation_precision_recall_f1():
    p, r, f1 = citation_scores([("d", "1"), ("d", "2")], {("d", "1")})
    assert p == pytest.approx(0.5)
    assert r == 1.0
    assert f1 == pytest.approx(2 * 0.5 * 1.0 / 1.5)
    assert citation_scores([], {("d", "1")}) == (0.0, 0.0, 0.0)


def test_contains_snippets_ignores_diacritics():
    ok, rate = contains_snippets("Người lao động được nghỉ 06 tháng.", ["06 tháng"])
    assert ok and rate == 1.0
    ok, rate = contains_snippets("Nội dung khác.", ["06 tháng"])
    assert not ok and rate == 0.0
    assert contains_snippets("bất kỳ", []) == (True, 1.0)


def test_percentile():
    assert percentile([], 0.5) == 0.0
    assert percentile([10, 20, 30, 40], 0.5) == 30
    assert percentile([10, 20, 30, 40], 0.95) == 40


def test_aggregate_and_markdown_report():
    answerable = QuestionResult(
        id="q1",
        question="Câu hỏi?",
        category="duration",
        answerable=True,
        gold_articles=["139"],
        doc_id="d",
        answer="06 tháng",
        confidence=0.8,
        evidence_sufficient=True,
        latency_ms=10.0,
        metrics={
            "recall@10": 1.0,
            "full_recall@10": 1.0,
            "mrr@10": 1.0,
            "ndcg@10": 1.0,
            "hit@1": 1.0,
            "citation_precision": 1.0,
            "citation_recall": 1.0,
            "citation_f1": 1.0,
            "contains_rate": 1.0,
            "contains_all": 1.0,
        },
    )
    unanswerable = QuestionResult(
        id="q2",
        question="Ngoài miền?",
        category="unanswerable",
        answerable=False,
        evidence_sufficient=False,
        latency_ms=20.0,
        metrics={},
    )
    report = aggregate([answerable, unanswerable], k=10)
    assert report["n_questions"] == 2
    assert report["retrieval"]["recall@10"] == 1.0
    assert report["refusal"]["refusal_accuracy"] == 1.0
    assert report["latency_ms"]["mean"] == 15.0

    markdown = to_markdown(report)
    assert "# Kết quả đánh giá Legal-RAG" in markdown
    assert "| Recall@10 | 1.0000 |" in markdown
    assert "| q2 |" in markdown


def test_aggregate_answer_rate_and_false_refusal_rate():
    answerable = QuestionResult(
        id="q1",
        question="Câu hỏi có đáp án?",
        category="duration",
        answerable=True,
        evidence_sufficient=False,
        answer_mode="extractive",
        latency_ms=10.0,
    )
    report = aggregate([answerable], k=10)

    assert report["answers"]["answer_rate"] == 0.0
    assert report["answers"]["false_refusal_rate"] == 1.0
    assert report["answers"]["answer_count"] == 1
    assert report["answers"]["false_refusal_count"] == 1
    assert report["per_question"][0]["answer_mode"] == "extractive"
