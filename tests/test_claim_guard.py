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
    ans = _answerer(mini_rag, "Không tìm thấy đủ căn cứ trong ngữ liệu để trả lời câu hỏi này.").ask(QUESTION)
    assert ans.claim_guard == "refusal"
    assert ans.llm_fallback is False and ans.evidence_sufficient is False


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
