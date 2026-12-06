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

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("final_eval", ROOT / "scripts" / "run_final_eval.py")
fe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fe)

OK = {"recall@10": 1, "hit@1": 1, "citation_precision": 1, "citation_recall": 1, "contains_all": 1, "contains_rate": 1}


def _row(**kw):
    base = {"id": "q", "question": "?", "answerable": True, "expected_behavior": "answer",
            "evidence_sufficient": True, "metrics": dict(OK), "llm_used": False, "claim_support": None}
    base.update(kw)
    return base


def test_taxonomy_labels():
    assert classify(_row()) is None
    assert classify(_row(metrics={**OK, "recall@10": 0})) == MISS_RETRIEVAL
    assert classify(_row(evidence_sufficient=False)) == WRONG_REFUSAL_ANSWERABLE
    assert classify(_row(metrics={**OK, "hit@1": 0})) == WRONG_ARTICLE
    assert classify(_row(llm_used=True, claim_support=0.5)) == UNSUPPORTED_CLAIM
    assert classify(_row(metrics={**OK, "citation_recall": 0.5})) == WRONG_CITATION
    assert classify(_row(metrics={**OK, "contains_all": 0, "contains_rate": 0.5})) == MISSING_CLAUSE
    assert classify(_row(metrics={**OK, "contains_all": 0, "contains_rate": 0})) == GENERATION
    assert classify(_row(answerable=False, expected_behavior="refuse")) == WRONG_ANSWER_UNANSWERABLE
    assert classify(_row(answerable=False, expected_behavior="refuse", evidence_sufficient=False)) is None
    assert classify(_row(answerable=False, expected_behavior="clarify")) == WRONG_CLARIFY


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
    assert info["path"] == "index_cand" and info["manifest_sha256"] and info["n_chunks"] >= 1
    comp = summary["comparisons"]["candidate"]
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
