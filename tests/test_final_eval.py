"""Kiểm thử #6 (W1-C6): một lệnh sinh báo cáo cuối + phân loại lỗi."""

from __future__ import annotations

import copy
import importlib.util
import json
import re
import shutil
from pathlib import Path

import pytest

from legal_rag.eval import Evaluator
from legal_rag.eval.analysis import (
    GENERATION, MISS_RETRIEVAL, MISSING_CLAUSE, UNSUPPORTED_CLAIM, WRONG_ANSWER_UNANSWERABLE,
    WRONG_ARTICLE, WRONG_CITATION, WRONG_CLARIFY, WRONG_REFUSAL_ANSWERABLE, classify, error_table,
)
from legal_rag.generate.prompts import refusal_message

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("final_eval", ROOT / "scripts" / "run_final_eval.py")
fe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fe)

OK = {"recall@10": 1, "hit@1": 1, "citation_precision": 1, "citation_recall": 1, "contains_all": 1, "contains_rate": 1}
REFUSAL = refusal_message()
ANSWER_TEXT = "Lao động nữ được nghỉ thai sản 06 tháng [1]."


def _row(**kw):
    base = {"id": "q", "question": "?", "answerable": True, "expected_behavior": "answer", "answer": ANSWER_TEXT,
            "answer_mode": "extractive", "evidence_sufficient": True, "metrics": dict(OK), "llm_used": False,
            "claim_support": None}
    base.update(kw)
    return base


def test_taxonomy_labels():
    assert classify(_row()) is None
    assert classify(_row(metrics={**OK, "recall@10": 0})) == MISS_RETRIEVAL
    assert classify(_row(answer=REFUSAL, evidence_sufficient=False)) == WRONG_REFUSAL_ANSWERABLE
    # #38 R-01: độ tin cậy thấp nhưng vẫn trả lời (đúng) thì là trả lời, không phải từ chối.
    assert classify(_row(evidence_sufficient=False, answer_mode="llm:x")) is None
    assert classify(_row(metrics={**OK, "hit@1": 0})) == WRONG_ARTICLE
    assert classify(_row(llm_used=True, claim_support=0.5)) == UNSUPPORTED_CLAIM
    assert classify(_row(metrics={**OK, "citation_recall": 0.5})) == WRONG_CITATION
    assert classify(_row(metrics={**OK, "contains_all": 0, "contains_rate": 0.5})) == MISSING_CLAUSE
    assert classify(_row(metrics={**OK, "contains_all": 0, "contains_rate": 0})) == GENERATION
    assert classify(_row(answerable=False, expected_behavior="refuse")) == WRONG_ANSWER_UNANSWERABLE
    assert classify(_row(answerable=False, expected_behavior="refuse", answer=REFUSAL,
                         evidence_sufficient=False)) is None
    assert classify(_row(answerable=False, expected_behavior="refuse", evidence_sufficient=False,
                         answer_mode="llm:x")) == WRONG_ANSWER_UNANSWERABLE
    assert classify(_row(answerable=False, expected_behavior="clarify")) == WRONG_CLARIFY
    assert classify(_row(answerable=False, expected_behavior="clarify", answer=REFUSAL)) is None
    assert classify(_row(answerable=False, expected_behavior="clarify", answer_mode="clarify",
                         answer="Bạn hỏi về luật nào?")) is None


def test_error_table_orders_by_severity():
    rows = [("dev", _row(id="a", metrics={**OK, "contains_all": 0, "contains_rate": 0})),
            ("ood", _row(id="b", answerable=False, expected_behavior="refuse")),
            ("dev", _row(id="c"))]
    table = error_table(rows)
    assert table["n_errors"] == 2
    assert [e["id"] for e in table["top"]] == ["b", "a"]
    assert table["counts"] == {WRONG_ANSWER_UNANSWERABLE: 1, GENERATION: 1}


def test_one_command_writes_all_reports(mini_rag, tmp_path):
    settings, index = mini_rag
    doc = index.docs[0].doc_id
    eval_dir = Path(settings.eval_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "questions.jsonl").write_text(json.dumps(
        {"id": "q1", "question": "Lao động nữ được nghỉ thai sản bao lâu?", "doc_id": doc,
         "gold_articles": ["1"], "answer_contains": ["06 tháng"], "answerable": True}, ensure_ascii=False) + "\n",
        encoding="utf-8")
    (eval_dir / "ood_hard.jsonl").write_text(json.dumps(
        {"id": "o1", "question": "Giá vàng hôm nay?", "answerable": False, "expected_behavior": "refuse",
         "doc_id": "", "gold_articles": [], "answer_contains": []}, ensure_ascii=False) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    reports = fe.run(settings, eval_dir=eval_dir, out_dir=out, warmup=0, k=10, progress=False)
    assert set(reports) == {"questions", "ood_hard"}
    assert (out / "results.json").exists() and (out / "final" / "ood_hard" / "results.json").exists()
    summary = fe.summarize(reports)
    assert summary["snapshot"]["mode"] == "extractive"
    # Embedder của chỉ mục đã nạp (không phải giá trị cấu hình "auto").
    assert summary["snapshot"]["embedder"].startswith("hashing")
    assert summary["snapshot"]["dense"] is not None and summary["snapshot"]["git_state"]
    assert summary["sets"]["ood_hard"]["retrieval"] is None  # không có câu có đáp án
    assert "refuse" in summary["sets"]["ood_hard"]["behavior"]
    md = fe.to_markdown(summary)
    for section in ("## Snapshot", "answer / refuse / clarify", "## Phân loại lỗi", "Top 10 lỗi",
                    "## Ví dụ định tính", "## Hạn chế"):
        assert section in md
    # B5 (#19): báo cáo phải nói rõ không có bộ test độc lập.
    assert "Không có bộ test độc lập" in md.split("## Hạn chế", 1)[1]


def test_set_without_doc_id_is_skipped_not_scored(mini_rag, tmp_path):
    """Bộ có câu có đáp án thiếu doc_id (vd. demo_questions.jsonl cũ) không được chấm ra 0."""
    settings, index = mini_rag
    doc = index.docs[0].doc_id
    eval_dir = Path(settings.eval_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "questions.jsonl").write_text(json.dumps(
        {"id": "q1", "question": "Lao động nữ được nghỉ thai sản bao lâu?", "doc_id": doc,
         "gold_articles": ["1"], "answer_contains": ["06 tháng"], "answerable": True}, ensure_ascii=False) + "\n",
        encoding="utf-8")
    (eval_dir / "demo_questions.jsonl").write_text(json.dumps(
        {"id": "d01", "question": "Nghỉ thai sản bao lâu?", "answerable": True, "gold_articles": ["1"]},
        ensure_ascii=False) + "\n", encoding="utf-8")
    skipped: dict[str, str] = {}
    reports = fe.run(settings, eval_dir=eval_dir, out_dir=tmp_path / "out", warmup=0, k=10, progress=False,
                     skipped=skipped)
    assert set(reports) == {"questions"}
    assert "doc_id" in skipped["demo_questions"] and "d01" in skipped["demo_questions"]
    summary = fe.summarize(reports, skipped=skipped)
    assert summary["skipped"] == skipped
    assert all(e["set"] != "demo_questions" for e in summary["errors"]["top"])
    md = fe.to_markdown(summary)
    assert "## Bộ bị bỏ qua" in md and "`demo_questions`" in md


def test_run_khac_chuan_khong_ghi_de_bao_cao_chinh_thuc(capsys):
    """Cùng quy ước #1 (review #33 R-04): --llm / --k khác mà thiếu --out thì dừng."""
    for argv in (["--llm"], ["--k", "5"]):
        assert fe.main(argv) == 2
        assert "--out" in capsys.readouterr().err


def test_bien_moi_truong_khac_chuan_cung_khong_ghi_de(capsys, monkeypatch, tmp_path):
    """Review #33 R-04a áp dụng cho cả lệnh báo cáo cuối: LEGAL_RAG_* đổi tham số
    quyết định kết quả mà thiếu --out thì dừng trước khi chạy gì."""
    monkeypatch.setenv("LEGAL_RAG_EVAL_DIR", str(tmp_path))  # lỡ chạy cũng không đụng data/eval
    monkeypatch.setenv("LEGAL_RAG_RERANKER", "none")

    def _must_not_run(*a, **kw):
        raise AssertionError("không được chạy eval khi khác chuẩn mà thiếu --out")

    monkeypatch.setattr(fe, "run", _must_not_run)
    assert fe.main([]) == 2
    err = capsys.readouterr().err
    assert "LEGAL_RAG_RERANKER=none" in err and "--out" in err
    assert list(tmp_path.iterdir()) == []



# ------------------------------------------------- so sánh, chi phí, bảng 1 trang (#6)
Q = "Lao động nữ được nghỉ thai sản bao lâu?"


def _write_sets(settings, index) -> Path:
    eval_dir = Path(settings.eval_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)
    doc = index.docs[0].doc_id
    (eval_dir / "questions.jsonl").write_text("".join(json.dumps(
        {"id": f"q{i}", "question": Q, "doc_id": doc, "gold_articles": ["1"], "answer_contains": ["06 tháng"],
         "answerable": True}, ensure_ascii=False) + "\n" for i in (1, 2)), encoding="utf-8")
    (eval_dir / "ood_hard.jsonl").write_text(json.dumps(
        {"id": "o1", "question": "Giá vàng hôm nay?", "answerable": False, "expected_behavior": "refuse",
         "doc_id": "", "gold_articles": [], "answer_contains": []}, ensure_ascii=False) + "\n", encoding="utf-8")
    return eval_dir


class _ScriptedLLM:
    name = "scripted"

    def __init__(self, usage=None):
        self.usage = usage
        self.last_usage = None

    def chat(self, system: str, user: str) -> str:
        self.last_usage = None if self.usage is None else dict(self.usage)
        blocks = re.split(r"(?=\[S\d+\])", user)
        idx = next((re.match(r"\[S(\d+)\]", b).group(1) for b in blocks
                    if b.startswith("[S") and "06 tháng" in b), "1")
        return f"Lao động nữ được nghỉ thai sản trước và sau khi sinh con là 06 tháng [S{idx}]."


def _full_run(mini_rag, tmp_path, *, with_candidate=True, with_llm=True):
    settings, index = mini_rag
    eval_dir = _write_sets(settings, index)
    out = tmp_path / "out"
    ev = Evaluator(settings, index=index)
    reports = fe.run(settings, eval_dir=eval_dir, out_dir=out, warmup=0, k=10, progress=False, evaluator=ev)
    variants = fe.run_retrieval_variants(ev, eval_dir=eval_dir, out_dir=out, warmup=0, k=10, progress=False)
    candidate = None
    if with_candidate:
        cand_dir = tmp_path / "index_cand"
        shutil.copytree(settings.index_dir, cand_dir)
        candidate = fe.run_candidate(settings, cand_dir, eval_dir=eval_dir, out_dir=out, warmup=0, k=10,
                                     progress=False)
    llm_reports = None
    if with_llm:
        llm_reports = fe.run_llm(copy.copy(settings), index, eval_dir=eval_dir, out_dir=out, warmup=0, k=10,
                                 progress=False, llm=_ScriptedLLM({"prompt_tokens": 1000, "completion_tokens": 50}))
    summary = fe.summarize(
        reports, variants=variants, candidate=candidate, llm_reports=llm_reports,
        cost_params={"gpu_usd_per_hour": 0.36, "gpu_label": "GPU test", "price_in": 1.0, "price_out": 2.0,
                     "price_label": "API test"},
        extra_snapshot={"corpus_sha256": "ab" * 32, "environment": {"python": "3.x"}},
        command="python scripts/run_final_eval.py --with-llm",
    )
    return settings, out, reports, variants, candidate, llm_reports, summary


def test_so_sanh_truy_hoi_cung_chi_muc_va_khoi_phuc_cau_hinh(mini_rag, tmp_path):
    settings, out, _reports, variants, *_rest, summary = _full_run(
        mini_rag, tmp_path, with_candidate=False, with_llm=False)
    assert set(variants) == {"bm25", "dense", "hybrid_no_article"}
    assert settings.article_ranking is True  # khôi phục sau khi so sánh
    for vid in variants:
        assert set(variants[vid]) == {"questions", "ood_hard"}
        assert (out / "final" / "compare" / vid / "questions" / "results.json").exists()
    assert variants["bm25"]["questions"]["settings"]["method"] == "bm25"
    assert variants["dense"]["questions"]["settings"]["method"] == "dense"
    assert variants["hybrid_no_article"]["questions"]["settings"]["article_ranking"] is False
    assert variants["hybrid_no_article"]["questions"]["settings"]["method"] == "hybrid"
    rows = summary["comparisons"]["retrieval"]["rows"]
    assert len(rows) == 2 * 4 and {r["config"] for r in rows} == {"default", "bm25", "dense", "hybrid_no_article"}
    md = fe.to_markdown(summary)
    assert "### BM25 / dense / hybrid và article-level tắt/bật" in md and "BM25 + article-level" in md
    # Không chạy candidate/LLM thì báo rõ là chưa chạy, không bịa số.
    assert md.count(fe.NOT_RUN) == 3


def test_so_sanh_truy_hoi_khoi_phuc_ca_khi_loi(mini_rag, tmp_path, monkeypatch):
    settings, index = mini_rag
    eval_dir = _write_sets(settings, index)
    ev = Evaluator(settings, index=index)
    calls = []

    def boom(*a, **kw):
        calls.append(settings.article_ranking)
        if len(calls) == 3:  # đang chạy cấu hình tắt article-level
            raise RuntimeError("lỗi giữa chừng")
        return {}

    monkeypatch.setattr(fe, "_run_sets", boom)
    with pytest.raises(RuntimeError):
        fe.run_retrieval_variants(ev, eval_dir=eval_dir, out_dir=tmp_path, warmup=0, k=10, progress=False)
    assert calls[-1] is False and settings.article_ranking is True


def test_chi_muc_candidate_va_llm_va_chi_phi(mini_rag, tmp_path):
    _settings, out, _reports, _v, candidate, _llm_reports, summary = _full_run(mini_rag, tmp_path)
    _cand_reports, info = candidate
    assert (out / "final" / "candidate" / "questions" / "results.json").exists()
    assert info["path"] == "index_cand" and info["n_chunks"] >= 1
    # #38 R-02: hai loại hash ghi riêng; định danh chuẩn hoá trùng results.json của lần đo.
    assert len(info["manifest_file_sha256"]) == 64 and len(info["index_manifest_hash"]) == 64
    comp = summary["comparisons"]["candidate"]
    v = comp["verification"]
    assert v["corpus_status"] == "chưa có tham chiếu" and v["verified_identical"] is False
    assert v["manifest_identity_consistent"] is True
    assert v["results_index_manifest_hash"] == [info["index_manifest_hash"]]
    assert comp["baseline"]["index_manifest_hash"] == _reports["questions"]["index_manifest_hash"]
    assert [r["index"] for r in comp["rows"] if r["set"] == "questions"] == ["baseline", "candidate"]
    # Cùng nội dung chỉ mục → cùng số.
    b, c = [r for r in comp["rows"] if r["set"] == "questions"]
    assert b["hit1"] == c["hit1"] and b["joint_strict"] == c["joint_strict"]

    assert (out / "final" / "llm" / "questions" / "results.json").exists()
    llm = summary["comparisons"]["llm"]
    assert llm["same_retrieval"]["questions"] == [2, 2]
    lrow = next(r for r in llm["rows"] if r["set"] == "questions" and r["mode"] == "llm")
    assert lrow["llm_used"] == 2 and lrow["claim_support"] == 1.0
    cost = summary["cost"]
    assert cost["n_questions"] == 3 and cost["n_llm_calls"] == 3  # 2 câu dev + 1 câu ood
    assert cost["prompt_tokens_per_call"] == 1000.0 and cost["completion_tokens_per_call"] == 50.0
    # API: (1000×1 + 50×2) / 1e6 USD mỗi lần gọi, mỗi câu một lần gọi → ×1000 câu.
    assert cost["api_usd_per_1000"] == pytest.approx(1.1)
    assert cost["gpu_usd_per_1000"] == pytest.approx(round(cost["llm_seconds_per_question"] * 0.36 / 3.6, 4))
    md = fe.to_markdown(summary)
    assert "### Extractive vs LLM" in md and "## Chi phí ước tính" in md and "USD / 1.000 câu" in md
    assert "GPU test" in md and "API test" in md and fe.NOT_RUN not in md
    assert "sha256 corpus" in md and "Môi trường" in md and "--with-llm" in md


def test_chi_phi_khong_tinh_api_khi_thieu_usage(mini_rag, tmp_path):
    settings, index = mini_rag
    eval_dir = _write_sets(settings, index)
    llm_reports = fe.run_llm(copy.copy(settings), index, eval_dir=eval_dir, out_dir=tmp_path, warmup=0, k=10,
                             progress=False, llm=_ScriptedLLM(None))
    cost = fe.estimate_cost({}, llm_reports, {"price_in": 1.0, "price_out": 2.0})
    assert cost["n_llm_calls_without_usage"] == 3 and cost["api_usd_per_1000"] is None


def test_run_llm_can_client_that(mini_rag, tmp_path):
    settings, index = mini_rag
    s = copy.copy(settings)
    s.llm_provider = "extractive"
    with pytest.raises(RuntimeError):
        fe.run_llm(s, index, eval_dir=_write_sets(settings, index), out_dir=tmp_path, warmup=0, k=10,
                   progress=False)


def test_bang_mot_trang(mini_rag, tmp_path):
    *_rest, summary = _full_run(mini_rag, tmp_path)
    slide = fe.to_slide(summary)
    assert slide.startswith("# Kết quả đánh giá — bảng 1 trang")
    for part in ("| questions |", "| ood_hard |", "- Truy hồi:", "- Chỉ mục:", "- Sinh:",
                 "Chi phí LLM ước tính / 1.000 câu", "**Lỗi:**", "**Giới hạn:**"):
        assert part in slide
    assert len(slide.splitlines()) <= 40


def test_with_llm_thieu_cau_hinh_thi_dung_truoc_khi_chay(monkeypatch, tmp_path, capsys):
    for var in ("LEGAL_RAG_LLM_PROVIDER", "LEGAL_RAG_LLM_MODEL", "LEGAL_RAG_LLM_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(fe, "run", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("không được chạy")))
    monkeypatch.setattr(fe.LegalIndex, "load", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("không nạp")))
    assert fe.main(["--with-llm", "--out", str(tmp_path)]) == 2
    assert "LEGAL_RAG_LLM_PROVIDER" in capsys.readouterr().err
    assert fe.main(["--with-llm", "--llm", "--out", str(tmp_path)]) == 2
    assert fe.main(["--candidate-index", str(tmp_path / "khong_co"), "--out", str(tmp_path)]) == 2
    assert "manifest.json" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_canh_bao_khi_dense_tat_va_commit_ngan(mini_rag, tmp_path):
    *_rest, summary = _full_run(mini_rag, tmp_path, with_candidate=False, with_llm=False)
    assert "Dense search tắt" not in fe.to_markdown(summary)
    summary["snapshot"]["dense"] = False
    assert "Dense search tắt trong lần chạy này" in fe.to_markdown(summary)
    assert fe._short_commit("eb95df70d1dfeb9431debd09498d50bb2f1b16d2+dirty") == "eb95df70d1df+dirty"
    assert fe._short_commit(None) == ""


# ------------------------------------------------------------------ review #38
from legal_rag.eval.metrics import (  # noqa: E402
    QuestionResult,
    aggregate,
    observed_behavior,
    score_behavior,
)
from legal_rag.eval.rescore import rescore_report  # noqa: E402

A07_ANSWER = ("Theo Điều 23 Luật Căn cước 2023 [1]:\n\n- Người từ đủ 14 tuổi trở lên được cấp thẻ căn cước "
              "theo trình tự, thủ tục quy định tại khoản 1 Điều này [1].")


def _a07(**kw) -> QuestionResult:
    """Tái hiện a07 (final/llm/ambiguous): LLM trả lời thẳng dù evidence_sufficient=false."""
    base = dict(id="a07", question="Bao nhiêu tuổi thì được?", category="ambiguous", answerable=False,
                answer=A07_ANSWER, confidence=0.5378, evidence_sufficient=False, answer_mode="llm:qwen2.5:14b",
                llm_used=True, claim_support=1.0, citation_faithfulness=1.0, claim_guard="passed",
                expected_behavior="clarify")
    base.update(kw)
    return QuestionResult(**base)


def test_r01_a07_tra_loi_khi_thieu_can_cu_khong_phai_clarify_dung():
    r = score_behavior(_a07())
    assert r.observed_behavior == "answer"
    assert r.metrics["behavior_correct"] == 0.0 and r.metrics["refusal_correct"] == 0.0
    rep = aggregate([r])
    assert rep["behavior"]["clarify"] == {"n": 1, "correct": 0, "accuracy": 0.0}
    assert rep["refusal"]["answered_while_insufficient"] == 1
    assert classify(rep["per_question"][0]) == WRONG_CLARIFY


@pytest.mark.parametrize("expected,answer,mode,sufficient,ok", [
    ("refuse", REFUSAL, "extractive", False, 1.0),
    ("refuse", ANSWER_TEXT, "llm:x", False, 0.0),      # trả lời dù thiếu căn cứ: refuse sai
    ("refuse", ANSWER_TEXT, "extractive", True, 0.0),
    ("refuse", "", "extractive", False, 1.0),          # không trả gì: không khẳng định
    ("clarify", REFUSAL, "llm:x", False, 1.0),
    ("clarify", "Bạn muốn hỏi về luật nào?", "clarify", False, 1.0),
    ("clarify", ANSWER_TEXT, "llm:x", False, 0.0),
    ("answer", ANSWER_TEXT, "llm:x", False, 1.0),      # trả lời đủ thông tin dù tin cậy thấp
    ("answer", REFUSAL, "llm:x", False, 0.0),
])
def test_r01_hanh_vi_theo_cau_tra_loi_thuc_te(expected, answer, mode, sufficient, ok):
    r = QuestionResult(id="x", question="?", answerable=expected == "answer", answer=answer, answer_mode=mode,
                       evidence_sufficient=sufficient, expected_behavior=expected,
                       metrics={k: float(v) for k, v in OK.items()} if expected == "answer" else {})
    assert score_behavior(r).metrics["behavior_correct"] == ok
    row = aggregate([r])["per_question"][0]
    assert (classify(row) is None) == (ok == 1.0)


def test_r01_ty_le_tra_loi_va_tu_choi_theo_hanh_vi_thuc_te():
    rows = [score_behavior(QuestionResult(id="a", question="?", answer=ANSWER_TEXT, answer_mode="llm:x",
                                          evidence_sufficient=False, metrics={"contains_all": 1.0})),
            score_behavior(QuestionResult(id="b", question="?", answer=REFUSAL, evidence_sufficient=False)),
            score_behavior(_a07(id="o1", expected_behavior="refuse", category="ood"))]
    rep = aggregate(rows)
    assert rep["answers"]["answer_rate"] == 0.5 and rep["answers"]["false_refusal_count"] == 1
    assert rep["refusal"]["n_refuse"] == 1 and rep["refusal"]["correct_refusals"] == 0
    assert rep["refusal"]["answered_while_insufficient"] == 2
    assert rep["by_category"]["ood"]["refusal_accuracy"] == 0.0
    assert rep["behavior"]["answer"]["correct"] == 1 and rep["behavior"]["refuse"]["correct"] == 0
    assert observed_behavior(REFUSAL) == "refuse" and observed_behavior(ANSWER_TEXT, "llm:x") == "answer"


def test_r01_runner_cham_theo_cau_tra_loi_thuc_te(mini_rag, tmp_path):
    """Runner + aggregate + taxonomy cùng tiêu chí: LLM trả lời khi độ tin cậy dưới ngưỡng."""
    settings, index = mini_rag
    path = tmp_path / "ambiguous.jsonl"
    path.write_text(json.dumps({"id": "a1", "question": Q, "answerable": False, "expected_behavior": "clarify",
                                "doc_id": "", "gold_articles": [], "answer_contains": []}, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    s = copy.copy(settings)
    s.min_confidence = 0.999  # buộc evidence_sufficient=False dù LLM vẫn trả lời
    ev = Evaluator(s, index=index)
    ev.answerer.llm = _ScriptedLLM()
    rep = ev.run(path, out_dir=tmp_path / "llm", k=10, progress=False)
    row = rep["per_question"][0]
    assert row["evidence_sufficient"] is False and row["observed_behavior"] == "answer"
    assert row["metrics"]["behavior_correct"] == 0.0
    assert rep["behavior"]["clarify"]["correct"] == 0 and rep["refusal"]["answered_while_insufficient"] == 1
    assert classify(row) == WRONG_CLARIFY
    ext = Evaluator(s, index=index).run(path, out_dir=tmp_path / "ext", k=10, progress=False)
    assert ext["per_question"][0]["observed_behavior"] == "refuse" and ext["behavior"]["clarify"]["correct"] == 1


def _old_style(rep: dict) -> dict:
    """Báo cáo như trước #38: không có observed_behavior, hành vi chấm theo evidence_sufficient."""
    old = copy.deepcopy(rep)
    for row in old["per_question"]:
        row.pop("observed_behavior", None)
        ok = (not row["evidence_sufficient"]) if row["expected_behavior"] != "answer" else (
            row["evidence_sufficient"] and row["metrics"].get("contains_all", 0) >= 1)
        row["metrics"]["behavior_correct"] = 1.0 if ok else 0.0
        if not row["answerable"]:
            row["metrics"]["refusal_correct"] = 0.0 if row["evidence_sufficient"] else 1.0
    old["behavior"]["clarify"] = {"n": 2, "correct": 2, "accuracy": 1.0}
    return old


def test_r01_cham_lai_chi_doi_phan_hanh_vi():
    rows = [score_behavior(_a07()), score_behavior(_a07(id="a08", answer=REFUSAL, llm_used=False,
                                                         answer_mode="extractive", claim_support=None))]
    old = _old_style(aggregate(rows))
    new, changed = rescore_report(old, provenance={"git_commit": "abc"})
    assert changed == ["a07"]
    assert new["behavior"]["clarify"] == {"n": 2, "correct": 1, "accuracy": 0.5}
    assert new["rescored"]["git_commit"] == "abc" and new["rescored"]["changed_ids"] == ["a07"]
    keep = ("retrieval", "citations", "joint", "ci95", "latency_ms", "generation", "claims")
    assert all(new[key] == old[key] for key in keep)
    for o, n in zip(old["per_question"], new["per_question"], strict=True):
        assert {k: v for k, v in n.items() if k not in ("metrics", "observed_behavior")} == \
               {k: v for k, v in o.items() if k != "metrics"}
    again, changed2 = rescore_report(new)
    assert changed2 == [] and again["behavior"] == new["behavior"]


def test_r01_rescore_sinh_lai_bao_cao_co_provenance(mini_rag, tmp_path):
    settings, out, reports, variants, candidate, llm_reports, summary = _full_run(mini_rag, tmp_path)
    (out / "final_report.json").write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
    path = out / "final" / "llm" / "ood_hard" / "results.json"
    rep = json.loads(path.read_text(encoding="utf-8"))
    rep["per_question"][0].update(answer=A07_ANSWER, evidence_sufficient=False)  # câu như a07, chấm theo luật cũ
    path.write_text(json.dumps(_old_style_one(rep), ensure_ascii=False), encoding="utf-8")
    new = fe.rescore_dir(out, command="python scripts/run_final_eval.py --rescore")
    rs = new["rescored"]
    assert rs["changed"]["final/llm/ood_hard/results.json"] == ["o1"]
    assert rs["source_git_commit"] == summary["snapshot"]["git_commit"] and rs["command"].endswith("--rescore")
    assert new["snapshot"] == summary["snapshot"] and new["errors"] == summary["errors"]
    assert new["sets"]["questions"]["retrieval"] == summary["sets"]["questions"]["retrieval"]
    lrow = next(r for r in new["comparisons"]["llm"]["rows"] if r["set"] == "ood_hard" and r["mode"] == "llm")
    assert lrow["behavior"] == "refuse 0/1"
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["rescored"]["changed_ids"] == ["o1"] and saved["per_question"][0]["observed_behavior"] == "answer"
    md = (out / "final_report.md").read_text(encoding="utf-8")
    assert "Chấm lại hành vi (#38 R-01)" in md and "`final/llm/ood_hard/results.json`: o1" in md
    assert "chấm lại hành vi tại" in (out / "slide_table.md").read_text(encoding="utf-8")


def _old_style_one(rep: dict) -> dict:
    for row in rep["per_question"]:
        row.pop("observed_behavior", None)
        if not row["answerable"]:
            ok = 0.0 if row["evidence_sufficient"] else 1.0
            row["metrics"].update(behavior_correct=ok, refusal_correct=ok)
    rep["behavior"]["refuse"] = {"n": 1, "correct": 1, "accuracy": 1.0}
    return rep


def test_r02_hai_loai_hash_va_xac_minh_candidate(mini_rag, tmp_path):
    *_rest, candidate, _llm, summary = _full_run(mini_rag, tmp_path)
    cand_reports, info = candidate
    v = fe.candidate_verification(info, cand_reports, {"corpus_sha256": "f" * 64, "doc": "docs/B2.md"})
    assert v["corpus_status"] == "không khớp" and not v["verified_identical"]
    summary["comparisons"]["candidate"]["verification"] = v
    summary["comparisons"]["candidate"]["candidate"]["label"] = "B2 dựng lại"
    md, slide = fe.to_markdown(summary), fe.to_slide(summary)
    assert "chưa xác minh đồng nhất với artifact gốc" in md and "docs/B2.md" in md
    assert "định danh manifest" in md and "sha256 file `manifest.json`" in md
    assert info["index_manifest_hash"][:16] in md and info["manifest_file_sha256"][:16] in md
    assert "B2 dựng lại (dựng lại, chưa xác minh đồng nhất với artifact gốc: corpus khác)" in slide
    same = fe.candidate_verification(info, cand_reports, {"corpus_sha256": info.get("corpus_sha256") or "x"})
    assert same["corpus_status"] == ("khớp" if info.get("corpus_sha256") else "không khớp")
    bad = fe.candidate_verification({**info, "index_manifest_hash": "0" * 64}, cand_reports, None)
    assert bad["manifest_identity_consistent"] is False


def test_r03_thieu_pham_vi_khong_ghi_de_bao_cao_chinh_thuc(capsys, monkeypatch, tmp_path):
    monkeypatch.setenv("LEGAL_RAG_EVAL_DIR", str(tmp_path))
    monkeypatch.setattr(fe, "run", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("không được chạy")))
    monkeypatch.setattr(fe.LegalIndex, "load", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("không nạp")))
    assert fe.main([]) == 2
    err = capsys.readouterr().err
    assert "thiếu --candidate-index" in err and "thiếu --with-llm" in err and "--out" in err
    assert fe.main(["--no-compare-retrieval", "--candidate-index", "x", "--with-llm"]) == 2
    assert "--no-compare-retrieval" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_r03_thu_muc_dich_con_ket_qua_cu_thi_dung(capsys, monkeypatch, tmp_path):
    out = tmp_path / "out"
    (out / "final" / "llm").mkdir(parents=True)
    monkeypatch.setattr(fe, "run", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("không được chạy")))
    monkeypatch.setattr(fe.LegalIndex, "load", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("không nạp")))
    assert fe.main(["--out", str(out), "--no-compare-retrieval"]) == 2
    assert "final/llm" in capsys.readouterr().err
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out"]


class _Resp:
    def __init__(self, status, data=None):
        self.status_code, self._data = status, data

    def json(self):
        return self._data


class _Client:
    base_url, model, api_key, timeout, config_error = "http://llm.test/v1", "m1", "", 20, ""

    def __init__(self, behaviour):
        self._requests = type("R", (), {"get": staticmethod(behaviour)})


def test_r03_preflight_llm(monkeypatch, capsys):
    def ok(url, headers, timeout):
        return _Resp(200, {"data": [{"id": "m1"}]})

    def missing(url, headers, timeout):
        return _Resp(200, {"data": [{"id": "khac"}]})

    def down(url, headers, timeout):
        raise ConnectionError("refused")

    assert fe._probe_models(_Client(ok)) is None
    assert "m1" in fe._probe_models(_Client(missing))
    assert "Không kết nối" in fe._probe_models(_Client(down))
    assert "HTTP 401" in fe._probe_models(_Client(lambda url, headers, timeout: _Resp(401)))
    assert fe._probe_models(_Client(lambda url, headers, timeout: _Resp(404))) is None
    assert "404" in capsys.readouterr().err
    s = copy.copy(fe.default_settings())
    s.llm_provider, s.llm_model, s.llm_base_url, s.llm_api_key = "openai", "gpt-x", "https://api.openai.com/v1", ""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert "API key" in fe.llm_preflight(s, probe=lambda c: None)
    s.llm_provider, s.llm_base_url = "ollama", "http://localhost:11434/v1"
    assert fe.llm_preflight(s, probe=lambda c: None) is None
    assert fe.llm_preflight(s, probe=lambda c: "sai model") == "sai model"


def test_r03_with_llm_preflight_truoc_khi_chay(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("LEGAL_RAG_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LEGAL_RAG_LLM_MODEL", "khong-co")
    monkeypatch.setattr(fe, "_probe_models", lambda client: "Model khong-co không có")
    monkeypatch.setattr(fe, "run", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("không được chạy")))
    monkeypatch.setattr(fe.LegalIndex, "load", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("không nạp")))
    out = tmp_path / "out"
    assert fe.main(["--with-llm", "--out", str(out)]) == 2
    assert "khong-co" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_r03_loi_giua_chung_khong_doi_thu_muc_dich(monkeypatch, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "final_report.md").write_text("cũ", encoding="utf-8")
    monkeypatch.setattr(fe.LegalIndex, "load", lambda *a, **kw: object())
    monkeypatch.setattr(fe, "Evaluator", lambda *a, **kw: object())

    def fake_run(settings, *, out_dir, **kw):
        (out_dir / "results.json").write_text("{}", encoding="utf-8")
        return {}

    monkeypatch.setattr(fe, "run", fake_run)
    monkeypatch.setattr(fe, "run_retrieval_variants",
                        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("đứt giữa chừng")))
    with pytest.raises(RuntimeError):
        fe.main(["--out", str(out), "--quiet"])
    assert sorted(p.name for p in out.iterdir()) == ["final_report.md"]
    assert (out / "final_report.md").read_text(encoding="utf-8") == "cũ"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out"]  # không để lại thư mục tạm


def test_r03_publish_chi_thay_phan_da_chay(tmp_path):
    out, stage = tmp_path / "out", tmp_path / "stage"
    for rel, text in (("results.json", "cũ"), ("final/llm/questions/results.json", "cũ"),
                      ("final/run_log/log.txt", "bằng chứng"), ("questions.jsonl", "bộ câu hỏi")):
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        (out / rel).write_text(text, encoding="utf-8")
    for rel in ("results.json", "final_report.md", "final/llm/ood_hard/results.json"):
        (stage / rel).parent.mkdir(parents=True, exist_ok=True)
        (stage / rel).write_text("mới", encoding="utf-8")
    fe.publish(stage, out)
    assert (out / "results.json").read_text(encoding="utf-8") == "mới"
    assert (out / "final_report.md").read_text(encoding="utf-8") == "mới"
    assert not (out / "final" / "llm" / "questions").exists()  # thư mục llm thay nguyên
    assert (out / "final" / "llm" / "ood_hard" / "results.json").read_text(encoding="utf-8") == "mới"
    assert (out / "final" / "run_log" / "log.txt").read_text(encoding="utf-8") == "bằng chứng"
    assert (out / "questions.jsonl").read_text(encoding="utf-8") == "bộ câu hỏi"
    assert not stage.exists()
