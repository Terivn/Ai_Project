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


# ------------------------------------------------------------- #2 (W1-C2)
from legal_rag.eval.metrics import (  # noqa: E402
    QuestionResult,
    aggregate,
    bootstrap_ci,
    joint_proxy,
    joint_strict,
)


def test_citation_recall_counts_every_gold_article():
    gold = {("d", "1"), ("d", "2")}
    p, r, f1 = citation_scores([("d", "1")], gold)
    assert p == 1.0
    assert r == pytest.approx(0.5)  # trước #2 là 1.0
    assert f1 == pytest.approx(2 * 1.0 * 0.5 / 1.5)


def test_citation_scores_deduplicate_by_article():
    gold = {("d", "1")}
    p, r, _ = citation_scores([("d", "1"), ("d", "1"), ("d", "9")], gold)
    assert p == pytest.approx(0.5)  # 1 đúng / 2 Điều duy nhất, không phải 2/3
    assert r == 1.0


def test_citation_thieu_so_dieu_tinh_la_trich_dan_sai():
    """Review #34 R-01: trích dẫn không định danh được Điều nằm trong mẫu số."""
    gold = {("d", "1")}
    p, r, f1 = citation_scores([("d", "1"), ("e", "")], gold)
    assert (p, r) == (pytest.approx(0.5), 1.0)
    assert f1 == pytest.approx(2 / 3)
    # Nhiều trích dẫn thiếu số Điều của cùng văn bản gộp làm một.
    p, _, _ = citation_scores([("d", "1"), ("e", ""), ("e", "")], gold)
    assert p == pytest.approx(0.5)
    # Chỉ có trích dẫn thiếu số Điều → precision 0, không phải "không có trích dẫn".
    assert citation_scores([("d", "")], gold) == (0.0, 0.0, 0.0)


def test_cung_so_dieu_khac_van_ban_la_trich_dan_sai():
    gold = {("d", "1")}
    p, r, _ = citation_scores([("d", "1"), ("e", "1")], gold)
    assert (p, r) == (pytest.approx(0.5), 1.0)


def test_joint_strict_tung_dieu_kien_doc_lap():
    """Review #34 R-02: mỗi điều kiện của joint_strict tự làm hỏng kết quả."""
    # Đủ Điều trong top-k nhưng chỉ trích 1/2 Điều vàng → strict 0 dù proxy 1.
    assert joint_strict(1.0, 0.5, 2, 1.0) == 0.0
    assert joint_proxy(1.0, 1.0, 1.0) == 1.0
    # Trích đủ nhưng top-k thiếu Điều vàng → strict 0.
    assert joint_strict(0.5, 1.0, 2, 1.0) == 0.0
    # Đủ cả hai nhưng thiếu thông tin vàng → strict 0.
    assert joint_strict(1.0, 1.0, 2, 0.5) == 0.0
    # Đủ cả ba → strict 1.
    assert joint_strict(1.0, 1.0, 2, 1.0) == 1.0
    # Câu một Điều: citation_recall 0.5 là đủ ngưỡng, 0.49 thì không.
    assert joint_strict(1.0, 0.5, 1, 1.0) == 1.0
    assert joint_strict(1.0, 0.49, 1, 1.0) == 0.0


def test_wrong_article_with_matching_snippet_fails_both_joints():
    # Như q20 cũ: chứa "15 năm" nhưng trả sai Điều → không được tính đúng.
    hit1, cit_p, cit_r, full_r, contains = 0.0, 0.0, 0.0, 1.0, 1.0
    assert joint_proxy(hit1, cit_p, contains) == 0.0
    assert joint_strict(full_r, cit_r, 1, contains) == 0.0


def test_missing_one_of_two_articles_fails_strict_but_not_proxy():
    hit1, contains = 1.0, 1.0
    cit_p, cit_r = 1.0, 0.5  # trích 1/2 Điều vàng
    full_r = 0.5             # chỉ 1/2 Điều trong top-k
    assert joint_proxy(hit1, cit_p, contains) == 1.0
    assert joint_strict(full_r, cit_r, 2, contains) == 0.0
    assert joint_strict(1.0, 1.0, 2, contains) == 1.0


def test_joint_strict_uses_claim_support_when_available():
    assert joint_strict(1.0, 1.0, 1, 1.0, claim_support=0.69) == 0.0
    assert joint_strict(1.0, 1.0, 1, 1.0, claim_support=0.7) == 1.0


def test_bootstrap_ci_is_deterministic_and_brackets_mean():
    values = [1.0] * 20 + [0.0] * 5
    lo, hi = bootstrap_ci(values)
    assert (lo, hi) == bootstrap_ci(values)
    assert lo <= sum(values) / len(values) <= hi
    assert bootstrap_ci([]) == (0.0, 0.0)
    assert bootstrap_ci([1.0] * 10) == (1.0, 1.0)


def test_aggregate_reports_joint_ci_and_categories():
    rows = [
        QuestionResult(id="a", question="", category="duration", answerable=True,
                       metrics={"hit@1": 1.0, "joint_proxy": 1.0, "joint_strict": 1.0,
                                "citation_f1": 1.0, "contains_all": 1.0}),
        QuestionResult(id="b", question="", category="multi", answerable=True,
                       metrics={"hit@1": 1.0, "joint_proxy": 1.0, "joint_strict": 0.0,
                                "citation_f1": 0.67, "contains_all": 1.0}),
        QuestionResult(id="c", question="", category="ood", answerable=False,
                       evidence_sufficient=False),
    ]
    report = aggregate(rows, k=10)
    assert report["joint"] == {"joint_proxy": 1.0, "joint_strict": 0.5}
    assert set(report["ci95"]) >= {"hit@1", "joint_proxy", "joint_strict", "citation_f1"}
    assert report["by_category"]["multi"]["joint_strict"] == 0.0
    assert report["by_category"]["ood"]["refusal_accuracy"] == 1.0
    md = to_markdown(report)
    assert "joint_strict" in md and "không** phải đúng tuyệt đối" in md
    assert "Khoảng tin cậy 95%" in md and "Theo nhóm câu hỏi" in md


def test_bo_khong_co_cau_tra_loi_duoc_ghi_na():
    rows = [QuestionResult(id="o", question="", category="ood", answerable=False,
                           evidence_sufficient=False)]
    report = aggregate(rows, k=10)
    assert report["n_answerable"] == 0
    assert "N/A" in to_markdown(report)
    full = aggregate([QuestionResult(id="a", question="", answerable=True,
                                     metrics={"hit@1": 1.0})], k=10)
    assert "N/A" not in to_markdown(full)

