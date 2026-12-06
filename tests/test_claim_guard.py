"""Kiểm thử #5 (W1-C5): claim-level citation guard + fallback extractive."""

from __future__ import annotations

import re

import pytest

from legal_rag.eval import Evaluator
from legal_rag.generate.answerer import CLAIM_GUARD_WARNING, RAGAnswerer
from legal_rag.generate.claims import SourceInfo, numbers_in, verify_claims
from legal_rag.generate.postprocess import rewrite_citation_markers
from legal_rag.types import Citation

SRC_139 = SourceInfo(
    text="Bộ luật Lao động 2019 Điều 139. Nghỉ thai sản 1. Lao động nữ được nghỉ "
    "thai sản trước và sau khi sinh con là 06 tháng; thời gian nghỉ trước khi "
    "sinh không quá 02 tháng.",
    article_no="139",
    clause="1",
)
SRC_MONEY = SourceInfo(text="Mức phạt tiền từ 5.000.000 đồng đến 10.000.000 đồng.", article_no="12")


# --------------------------------------------------------------- claims.py
def test_wrong_number_is_rejected():
    rep = verify_claims("Lao động nữ được nghỉ thai sản 12 tháng [S1].", {1: SRC_139})
    assert rep.claim_support == 0.0
    assert rep.number_mismatch and rep.needs_guard
    assert "12" in rep.claims[0].reasons[0]


def test_wrong_article_is_rejected():
    rep = verify_claims("Theo Điều 140, lao động nữ được nghỉ 06 tháng [S1].", {1: SRC_139})
    assert rep.claim_support == 0.0
    assert any("Điều 140" in r for r in rep.claims[0].reasons)


def test_correct_number_and_article_pass_even_with_leading_zero():
    rep = verify_claims(
        "Theo Điều 139, lao động nữ được nghỉ thai sản 6 tháng [S1]; trước khi sinh "
        "không quá 02 tháng [S1].",
        {1: SRC_139},
    )
    assert rep.claim_support == 1.0
    assert rep.citation_faithfulness == 1.0
    assert not rep.needs_guard


def test_added_negation_is_flagged():
    src = SourceInfo(text="Người lao động được nghỉ việc riêng 03 ngày khi kết hôn.", article_no="115")
    rep = verify_claims("Người lao động không được nghỉ khi kết hôn [S1].", {1: src})
    assert rep.claim_support == 0.0
    assert any("không" in r for r in rep.claims[0].reasons)


def test_money_with_thousand_separators_matches():
    assert numbers_in("phạt 5000000 đồng") == {"5000000"}
    rep = verify_claims("Mức phạt từ 5.000.000 đến 10.000.000 đồng [S1].", {1: SRC_MONEY})
    assert rep.claim_support == 1.0


def test_invalid_marker_lowers_faithfulness_and_is_removed():
    text = "Lao động nữ được nghỉ 06 tháng [S1]. Ngoài ra còn được trợ cấp [S9]."
    rep = verify_claims(text, {1: SRC_139})
    assert rep.total_markers == 2 and rep.valid_markers == 1
    assert rep.citation_faithfulness == 0.5
    assert rep.invalid_marker_ratio == 0.5 and rep.needs_guard
    cite = Citation(index=1, chunk_id="c1", doc_title="BLLĐ", article_no="139")
    new_text, citations, warnings = rewrite_citation_markers(text, [cite])
    assert "[S9]" not in new_text and "[9]" not in new_text
    assert [c.chunk_id for c in citations] == ["c1"]


def test_uncited_sentence_with_unknown_number_counts_as_mismatch():
    rep = verify_claims("Lao động nữ được nghỉ 06 tháng [S1]. Mức hưởng là 75%.", {1: SRC_139})
    assert rep.number_mismatch


# ---------------------------------------------------------- tích hợp answerer
class _ScriptedLLM:
    """LLM giả: chèn đúng chỉ số [S i] của khối ngữ cảnh chứa '06 tháng'."""

    name = "scripted"

    def __init__(self, template: str):
        self.template = template

    def chat(self, system: str, user: str) -> str:
        blocks = re.split(r"(?=\[S\d+\])", user)
        idx = next(
            (re.match(r"\[S(\d+)\]", b).group(1) for b in blocks if b.startswith("[S") and "06 tháng" in b),
            "1",
        )
        return self.template.replace("{i}", idx)


QUESTION = "Lao động nữ được nghỉ thai sản bao lâu?"


def _answerer(mini_rag, template):
    settings, index = mini_rag
    answerer = RAGAnswerer(settings, index=index)
    answerer.llm = _ScriptedLLM(template)
    return answerer


def test_supported_llm_answer_passes_guard(mini_rag):
    ans = _answerer(mini_rag, "Lao động nữ được nghỉ thai sản trước và sau khi sinh con là 06 tháng [S{i}].").ask(QUESTION)
    assert ans.mode == "llm:scripted" and ans.llm_used
    assert ans.claim_guard == "passed"
    assert ans.claim_support == 1.0 and ans.citation_faithfulness == 1.0
    assert ans.citations and not ans.llm_fallback


def test_fabricated_number_falls_back_to_extractive(mini_rag):
    ans = _answerer(mini_rag, "Lao động nữ được nghỉ thai sản 12 tháng [S{i}].").ask(QUESTION)
    assert ans.mode == "extractive" and ans.llm_fallback is True
    assert ans.claim_guard == "fallback" and ans.llm_error_type == "claim_guard"
    assert ans.claim_support == 0.0
    assert any(CLAIM_GUARD_WARNING in w for w in ans.warnings)
    assert "12 tháng" not in ans.answer and "06 tháng" in ans.answer


def test_unsupported_sentence_is_removed_but_llm_answer_kept(mini_rag):
    ans = _answerer(
        mini_rag,
        "Lao động nữ được nghỉ thai sản trước và sau khi sinh con là 06 tháng [S{i}]. "
        "Ngoài ra được thưởng thêm 3 tháng lương [S{i}].",
    ).ask(QUESTION)
    assert ans.mode == "llm:scripted" and ans.claim_guard == "filtered"
    assert "3 tháng lương" not in ans.answer and "06 tháng" in ans.answer
    assert ans.claim_support == pytest.approx(0.5)
    assert any(CLAIM_GUARD_WARNING in w for w in ans.warnings)


def test_llm_refusal_is_kept_without_fallback(mini_rag):
    refusal = "Không tìm thấy đủ căn cứ trong ngữ liệu để trả lời câu hỏi này."
    ans = _answerer(mini_rag, refusal).ask(QUESTION)
    assert ans.claim_guard == "refusal"
    assert ans.llm_fallback is False and ans.evidence_sufficient is False
    # Refusal thuần túy được giữ nguyên văn, không bị guard can thiệp.
    assert ans.answer == refusal and ans.mode == "llm:scripted"
    assert not any(CLAIM_GUARD_WARNING in w for w in ans.warnings)


# ------------------------------------------- #36 R-01: refusal không miễn guard
@pytest.mark.parametrize(
    "template",
    [
        # Ví dụ của reviewer: câu từ chối + một câu sai số liệu (nguồn: 06 tháng).
        (
            "Không tìm thấy đủ căn cứ để trả lời câu hỏi này. "
            "Tuy nhiên, lao động nữ được nghỉ thai sản 12 tháng [S{i}]."
        ),
        # Gộp vào cùng một câu: cụm từ chối không được che claim sai.
        "Không tìm thấy đủ căn cứ, tuy nhiên lao động nữ được nghỉ thai sản 12 tháng [S{i}].",
        # Claim sai Điều đi kèm lời từ chối.
        (
            "Tôi không tìm thấy đủ căn cứ trong các văn bản hiện có. "
            "Theo Điều 140, lao động nữ được nghỉ 06 tháng [S{i}]."
        ),
    ],
)
def test_refusal_with_flagged_claim_is_not_returned_verbatim(mini_rag, template):
    from legal_rag.generate.postprocess import is_refusal
    from legal_rag.generate.prompts import refusal_message

    ans = _answerer(mini_rag, template).ask(QUESTION)
    assert "12 tháng" not in ans.answer and "Điều 140" not in ans.answer
    # Vẫn là từ chối (không lật sang trả lời extractive), không tính là fallback.
    assert ans.answer == refusal_message() and is_refusal(ans.answer)
    assert ans.mode == "llm:scripted" and ans.llm_fallback is False
    assert ans.claim_guard == "filtered" and ans.evidence_sufficient is False
    assert not ans.citations
    assert any(CLAIM_GUARD_WARNING in w and "từ chối" in w for w in ans.warnings)


def test_refusal_with_supported_explanation_is_kept(mini_rag):
    """Refusal kèm câu giải thích được nguồn hỗ trợ: mọi câu đã qua verifier → giữ."""
    template = (
        "Tôi không tìm thấy đủ căn cứ trong các văn bản hiện có để trả lời câu hỏi này. "
        "Ngữ liệu chỉ quy định lao động nữ được nghỉ thai sản trước và sau khi sinh con là 06 tháng [S{i}]."
    )
    ans = _answerer(mini_rag, template).ask(QUESTION)
    assert ans.claim_guard == "refusal" and ans.llm_fallback is False
    assert "06 tháng" in ans.answer and ans.citations
    assert ans.evidence_sufficient is False


# -------------------------- #36 R-02: claim bị gắn cờ không được đi qua guard
R02_TEMPLATE = (
    "Theo quy định:\n"
    "- Theo Điều 1, lao động nữ được nghỉ thai sản trước và sau khi sinh con là 06 tháng [S{i}].\n"
    "- Thời gian nghỉ trước khi sinh không quá 02 tháng [S{i}].\n"
    "- Theo Điều 140, thời gian nghỉ thai sản là 06 tháng [S{i}].\n"
    "- Lao động nữ được nghỉ thai sản 06 tháng [S{i}]."
)


SRC_1 = SourceInfo(  # giống Điều 1 của chỉ mục mini (tests/conftest.py)
    text="Luật Lao động 2019 Điều 1. Nghỉ thai sản 1. Lao động nữ được nghỉ thai sản "
    "trước và sau khi sinh con là 06 tháng; thời gian nghỉ trước khi sinh không quá 02 tháng.",
    article_no="1",
    clause="1",
)


def test_r02_aggregate_passes_but_wrong_article_is_flagged():
    text = R02_TEMPLATE.replace("{i}", "1")
    rep = verify_claims(text, {1: SRC_1})
    # 3 claim đúng + 1 claim sai Điều: tổng vẫn đạt ngưỡng, guard tổng không kích hoạt.
    assert rep.claim_support == pytest.approx(0.75)
    assert not rep.number_mismatch and rep.invalid_marker_ratio == 0.0
    assert not rep.needs_guard
    assert [c.text for c in rep.flagged_claims] == ["- Theo Điều 140, thời gian nghỉ thai sản là 06 tháng [S1]."]
    kept = rep.without_flagged(text)
    assert "Điều 140" not in kept
    assert kept.splitlines() == [
        "Theo quy định:",
        "- Theo Điều 1, lao động nữ được nghỉ thai sản trước và sau khi sinh con là 06 tháng [S1].",
        "- Thời gian nghỉ trước khi sinh không quá 02 tháng [S1].",
        "- Lao động nữ được nghỉ thai sản 06 tháng [S1].",
    ]


def test_without_flagged_inline_sentence_keeps_spacing():
    text = "Được nghỉ 06 tháng [S1]. Theo Điều 140, nghỉ 06 tháng [S1]. Trước sinh không quá 02 tháng [S1]."
    rep = verify_claims(text, {1: SRC_139})
    assert rep.without_flagged(text) == "Được nghỉ 06 tháng [S1]. Trước sinh không quá 02 tháng [S1]."


def test_r02_wrong_article_claim_removed_from_llm_answer(mini_rag):
    ans = _answerer(mini_rag, R02_TEMPLATE).ask(QUESTION)
    assert ans.mode == "llm:scripted" and ans.llm_fallback is False
    assert ans.claim_guard == "filtered"
    assert "Điều 140" not in ans.answer
    assert "02 tháng" in ans.answer and ans.answer.count("06 tháng") == 2
    assert "\n- " in ans.answer  # giữ bố cục gạch đầu dòng
    # Metric giữ nguyên công thức: claim_support tính trên đầu ra LLM gốc.
    assert ans.claim_support == pytest.approx(0.75)
    assert any(CLAIM_GUARD_WARNING in w and "Điều 140" in w for w in ans.warnings)


def test_r02_filtered_is_not_counted_as_fallback(mini_rag):
    settings, index = mini_rag
    ev = Evaluator(settings, index=index)
    ev.answerer.llm = _ScriptedLLM(R02_TEMPLATE)
    rows = [{"id": "q1", "question": QUESTION, "doc_id": index.docs[0].doc_id,
             "gold_articles": ["1"], "answer_contains": ["06 tháng"]}]
    report = ev.evaluate(rows, progress=False)
    assert report["claims"]["guard"] == {"filtered": 1}
    assert report["generation"]["llm_fallback_count"] == 0


def test_no_answer_cites_missing_chunk_or_wrong_number(mini_rag):
    settings, index = mini_rag
    for template in (
        "Được nghỉ 12 tháng [S{i}].",
        "Được nghỉ 06 tháng [S99].",
        "Lao động nữ được nghỉ thai sản trước và sau khi sinh con là 06 tháng [S{i}]. Thêm 9 tháng [S{i}].",
    ):
        ans = _answerer(mini_rag, template).ask(QUESTION)
        ids = {c.chunk_id for c in ans.citations}
        known = set(index.chunk_by_id) | set(index.parents)  # parent "::full" là nguồn hợp lệ
        assert ids <= known
        assert "12 tháng" not in ans.answer and "9 tháng" not in ans.answer


def test_eval_report_has_faithfulness_and_claim_support(mini_rag):
    settings, index = mini_rag
    ev = Evaluator(settings, index=index)
    ev.answerer.llm = _ScriptedLLM("Lao động nữ được nghỉ thai sản 12 tháng [S{i}].")
    rows = [{"id": "q1", "question": QUESTION, "doc_id": index.docs[0].doc_id,
             "gold_articles": ["1"], "answer_contains": ["06 tháng"]}]
    report = ev.evaluate(rows, progress=False)
    claims = report["claims"]
    assert claims["n_llm_outputs"] == 1
    assert claims["claim_support"] == 0.0 and claims["guard"] == {"fallback": 1}
    assert "citation_faithfulness" in claims
