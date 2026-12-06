"""Kiểm thử #6 (W1-C6): một lệnh sinh báo cáo cuối + phân loại lỗi."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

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

