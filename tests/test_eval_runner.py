"""Kiểm thử #1 (W1-C1): eval sạch, một nguồn số liệu."""

from __future__ import annotations

import hashlib
import json

import pytest

from legal_rag import __main__ as cli
from legal_rag.eval import Evaluator
from legal_rag.generate import answerer as answerer_module
from legal_rag.generate.answerer import RAGAnswerer
from legal_rag.generate.llm import LLMError

QUESTIONS = [
    {
        "id": "q01",
        "question": "Lao động nữ được nghỉ thai sản bao lâu?",
        "doc_id": "",
        "gold_articles": ["1"],
        "answer_contains": ["06 tháng"],
        "category": "duration",
    },
    {
        "id": "q02",
        "question": "Giá vàng hôm nay bao nhiêu?",
        "answerable": False,
        "category": "ood",
    },
]


def _write_questions(path, rows=QUESTIONS):
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    return path


def _fill_doc_id(index, rows=QUESTIONS):
    doc_id = index.docs[0].doc_id
    return [{**r, "doc_id": doc_id} if r.get("gold_articles") else r for r in rows]


class _ExplodingLLM:
    name = "must-not-be-called"

    def chat(self, system, user):  # pragma: no cover - được gọi là lỗi
        raise AssertionError("chế độ extractive không được gọi LLM")


class _FailLLM:
    name = "fail"

    def chat(self, system, user):
        raise LLMError("HTTP 401 giả lập")


def test_answer_splits_retrieval_and_generation_time(mini_rag):
    settings, index = mini_rag
    ans = RAGAnswerer(settings, index=index).ask(QUESTIONS[0]["question"])
    assert ans.retrieval_ms > 0
    assert ans.generation_ms >= 0
    assert ans.latency_ms == pytest.approx(ans.retrieval_ms + ans.generation_ms, rel=1e-6)
    assert ans.llm_used is False and ans.llm_fallback is False and ans.llm_error == ""
    data = ans.to_dict()
    for key in ("retrieval_ms", "generation_ms", "llm_used", "llm_error"):
        assert key in data


def test_report_records_mode_warmup_and_provenance(mini_rag, tmp_path):
    settings, index = mini_rag
    qpath = _write_questions(tmp_path / "q.jsonl", _fill_doc_id(index))
    report = Evaluator(settings, index=index).run(
        qpath, out_dir=tmp_path / "out", progress=False, warmup=1
    )
    assert report["settings"]["mode"] == "extractive"
    assert report["warmup"] == 1
    assert report["n_questions"] == 2  # warmup không làm thay đổi số câu chấm điểm
    assert report["generation"]["llm_used"] == 0
    assert report["generation"]["llm_fallback"] == 0
    assert set(report["latency_ms"]) >= {"mean", "p50", "p95", "retrieval", "generation"}
    assert "git_commit" in report and "dataset" in report
    assert len(report["index_manifest_hash"]) == 64
    row = report["per_question"][0]
    assert row["answer_mode"] == "extractive"
    assert row["llm_used"] is False
    md = (tmp_path / "out" / "results.md").read_text(encoding="utf-8")
    assert "## Cấu hình chạy" in md and "Chế độ trả lời" in md and "Warmup" in md
    assert json.loads((tmp_path / "out" / "results.json").read_text(encoding="utf-8"))["warmup"] == 1


def test_warmup_questions_are_not_scored(mini_rag, tmp_path, monkeypatch):
    settings, index = mini_rag
    ev = Evaluator(settings, index=index)
    calls = []
    real_ask = ev.answerer.ask

    def counting_ask(question, **kw):
        calls.append(question)
        return real_ask(question, **kw)

    monkeypatch.setattr(ev.answerer, "ask", counting_ask)
    report = ev.evaluate(_fill_doc_id(index), progress=False, warmup=2)
    assert len(calls) == 4  # 2 warmup + 2 câu chấm điểm
    assert report["n_questions"] == 2


def test_extractive_mode_never_calls_llm(mini_rag, tmp_path):
    settings, index = mini_rag
    ev = Evaluator(settings, index=index)
    assert ev.answerer.llm is None  # provider extractive → không dựng client
    report = ev.evaluate(_fill_doc_id(index), progress=False)
    assert report["generation"]["llm_used"] == 0


def test_llm_failure_is_counted_as_fallback(mini_rag):
    settings, index = mini_rag
    ev = Evaluator(settings, index=index)
    ev.answerer.llm = _FailLLM()
    report = ev.evaluate(_fill_doc_id(index), progress=False)
    gen = report["generation"]
    assert gen["llm_fallback"] >= 1
    assert gen["llm_errors"].get("LLMError", 0) >= 1
    row = report["per_question"][0]
    assert row["llm_fallback"] is True and row["llm_error"].startswith("LLMError")


def test_cli_eval_ignores_env_llm_without_flag(mini_rag, tmp_path, monkeypatch, capsys):
    settings, index = mini_rag
    qpath = _write_questions(tmp_path / "q.jsonl", _fill_doc_id(index))
    settings.llm_provider = "openai"  # giống .env cũ đặt openai với key sai
    monkeypatch.setattr(cli, "_settings_from_args", lambda args: settings)
    built = []
    real_build = answerer_module.build_llm

    def spy_build(s):
        built.append(s.llm_provider)
        return real_build(s)

    monkeypatch.setattr(answerer_module, "build_llm", spy_build)
    code = cli.main(["eval", "--questions", str(qpath), "--out", str(tmp_path / "o"), "--warmup", "0"])
    assert code == 0
    assert built == ["extractive"]
    err = capsys.readouterr().err
    assert "eval mặc định" in err
    report = json.loads((tmp_path / "o" / "results.json").read_text(encoding="utf-8"))
    assert report["settings"]["mode"] == "extractive"


def test_cli_eval_llm_flag_requires_provider(mini_rag, tmp_path, monkeypatch):
    settings, index = mini_rag
    qpath = _write_questions(tmp_path / "q.jsonl", _fill_doc_id(index))
    monkeypatch.setattr(cli, "_settings_from_args", lambda args: settings)
    assert cli.main(["eval", "--questions", str(qpath), "--llm"]) == 2


def test_manifest_hash_khong_phu_thuoc_crlf_va_khop_index_version(tmp_path):
    """Cùng manifest, LF hay CRLF (git autocrlf trên Windows) → cùng hash;
    12 ký tự đầu khớp ``index_version`` của /health (A3, #23)."""
    from legal_rag.eval.runner import _manifest_hash

    body = '{\n  "n_chunks": 3,\n  "embedder": "hashing-256",\n  "doc2query": false\n}'
    lf, crlf = tmp_path / "lf", tmp_path / "crlf"
    lf.mkdir()
    crlf.mkdir()
    (lf / "manifest.json").write_bytes(body.encode("utf-8"))
    (crlf / "manifest.json").write_bytes(body.replace("\n", "\r\n").encode("utf-8"))
    assert (lf / "manifest.json").read_bytes() != (crlf / "manifest.json").read_bytes()

    h = _manifest_hash(lf)
    assert len(h) == 64 and h == _manifest_hash(crlf)
    canonical = json.dumps(json.loads(body), sort_keys=True, ensure_ascii=False)
    assert h[:12] == hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
    assert _manifest_hash(tmp_path / "khong-co") == ""
    (tmp_path / "hong").mkdir()
    (tmp_path / "hong" / "manifest.json").write_text("{khong phai json", encoding="utf-8")
    assert _manifest_hash(tmp_path / "hong") == ""
