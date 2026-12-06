"""Kiểm thử #1 (W1-C1): eval sạch, một nguồn số liệu."""

from __future__ import annotations

import hashlib
import json
import logging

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

    body = (
        '{\n  "n_chunks": 3,\n  "n_docs": 1,\n  "n_parents": 2,\n'
        '  "embedder": "hashing-256",\n  "doc2query": false\n}'
    )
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


# --------------------------------------------------------------------------
# Review #33 (B) — R-01..R-04
# --------------------------------------------------------------------------
SECRET = "SECRET-MARKER-7f3a acct=demo-tenant"


class _LeakyLLM:
    name = "leaky"

    def chat(self, system, user):
        raise LLMError(f'LLM trả về HTTP 500: {{"error": "{SECRET}"}}')


class _FakeResp:
    status_code = 500
    text = f'{{"error": {{"message": "{SECRET}"}}}}'


class _FakeRequests:
    def post(self, *args, **kwargs):
        return _FakeResp()


def test_r01_safe_error_summary_chi_giu_ten_loai_va_ma_http():
    from legal_rag.generate.errors import safe_error_summary

    assert safe_error_summary(LLMError(f"LLM trả về HTTP 401: {SECRET}")) == "LLMError: HTTP 401"
    assert safe_error_summary(LLMError(SECRET)) == "LLMError"

    class _Typed(LLMError):
        error_type = "rate_limit"

    assert safe_error_summary(_Typed(f"HTTP 429 {SECRET}")) == "_Typed: rate_limit, HTTP 429"


def test_r01_loi_llm_khong_lo_noi_dung_phan_hoi(mini_rag, tmp_path, caplog):
    """Nội dung phản hồi của nhà cung cấp không được đi vào API, báo cáo hay log."""
    settings, index = mini_rag
    ev = Evaluator(settings, index=index)
    ev.answerer.llm = _LeakyLLM()
    qpath = _write_questions(tmp_path / "q.jsonl", _fill_doc_id(index))
    with caplog.at_level(logging.DEBUG):
        report = ev.run(qpath, out_dir=tmp_path / "out", progress=False)
        ans = ev.answerer.ask(QUESTIONS[0]["question"])
    assert ans.llm_fallback is True and ans.llm_error == "LLMError: HTTP 500"
    assert report["generation"]["llm_errors"].get("LLMError", 0) >= 1
    blobs = {
        "answer": json.dumps(ans.to_dict(), ensure_ascii=False),
        "results.json": (tmp_path / "out" / "results.json").read_text(encoding="utf-8"),
        "results.md": (tmp_path / "out" / "results.md").read_text(encoding="utf-8"),
        "log": caplog.text,
    }
    for where, text in blobs.items():
        assert "SECRET-MARKER" not in text, where


def test_r01_client_khong_log_body_phan_hoi(mini_rag, caplog):
    from legal_rag.generate.llm import OpenAICompatibleClient

    settings, index = mini_rag
    client = OpenAICompatibleClient(
        base_url="http://llm.invalid/v1", model="m", api_key="sk-test", max_retries=0
    )
    client._requests = _FakeRequests()
    answerer = RAGAnswerer(settings, index=index)
    answerer.llm = client
    with caplog.at_level(logging.DEBUG):
        ans = answerer.ask(QUESTIONS[0]["question"])
    assert ans.llm_fallback is True
    assert "SECRET-MARKER" not in caplog.text
    assert "SECRET-MARKER" not in json.dumps(ans.to_dict(), ensure_ascii=False)


def test_r02_dinh_danh_lay_luc_nap_khong_nhan_nham_ban_moi(mini_rag, tmp_path, monkeypatch):
    """Dataset/manifest đổi trong lúc chạy: báo cáo giữ định danh của bản đã dùng."""
    settings, index = mini_rag
    qpath = _write_questions(tmp_path / "q.jsonl", _fill_doc_id(index))
    original_sha = hashlib.sha256(qpath.read_bytes()).hexdigest()
    ev = Evaluator(settings, index=index)
    loaded_hash = ev.index_manifest_hash
    assert len(loaded_hash) == 64
    manifest = settings.index_dir / "manifest.json"
    original_manifest = manifest.read_bytes()
    real_evaluate = ev.evaluate

    def evaluate_then_mutate(*args, **kwargs):
        report = real_evaluate(*args, **kwargs)
        qpath.write_text(qpath.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        data = json.loads(original_manifest)
        data["_changed_during_run"] = True
        manifest.write_text(json.dumps(data), encoding="utf-8")
        return report

    monkeypatch.setattr(ev, "evaluate", evaluate_then_mutate)
    try:
        report = ev.run(qpath, out_dir=tmp_path / "out", progress=False)
    finally:
        manifest.write_bytes(original_manifest)
    assert report["dataset"]["sha256"] == original_sha
    assert report["index_manifest_hash"] == loaded_hash
    warnings = " ".join(report["provenance_warnings"])
    assert "Bộ câu hỏi" in warnings and "manifest.json" in warnings
    md = (tmp_path / "out" / "results.md").read_text(encoding="utf-8")
    assert "Cảnh báo provenance" in md


def test_r02_git_ghi_sha_day_du_va_trang_thai(mini_rag, tmp_path):
    settings, index = mini_rag
    qpath = _write_questions(tmp_path / "q.jsonl", _fill_doc_id(index))
    report = Evaluator(settings, index=index).run(qpath, out_dir=tmp_path / "o", progress=False)
    git = report["git"]
    assert git["state"] in {"clean", "dirty", "unknown"}
    if git["commit"]:
        assert len(git["commit"]) == 40 and report["git_commit"].startswith(git["short"])


def test_r02_manifest_khong_phai_object_thi_khong_co_hash(tmp_path):
    from legal_rag.eval.runner import _manifest_hash

    for body in ("[1, 2]", "42", '"abc"', "{}"):
        (tmp_path / "manifest.json").write_text(body, encoding="utf-8")
        assert _manifest_hash(tmp_path) == "", body


def test_r03_warmup_ghi_so_luot_thuc_su_chay(mini_rag, monkeypatch):
    settings, index = mini_rag
    ev = Evaluator(settings, index=index)
    calls = []
    real_ask = ev.answerer.ask
    monkeypatch.setattr(ev.answerer, "ask", lambda q, **kw: calls.append(q) or real_ask(q, **kw))
    report = ev.evaluate(_fill_doc_id(index), progress=False, warmup=10)
    assert len(calls) == 2 + 2  # bộ chỉ có 2 câu → warmup thực tế 2
    assert report["warmup"] == 2 and report["warmup_requested"] == 10
    assert report["settings"]["method"] == "hybrid"


def test_r03_che_do_thuc_te_tach_khoi_che_do_cau_hinh(mini_rag):
    settings, index = mini_rag
    ev = Evaluator(settings, index=index)
    ev.answerer.llm = _FailLLM()  # cấu hình LLM nhưng mọi câu đều fallback
    report = ev.evaluate(_fill_doc_id(index), progress=False)
    assert report["settings"]["mode"] == "llm:fail"
    assert report["generation"]["mode_effective"] == "extractive"
    assert report["generation"]["llm_used"] == 0


def test_r04_run_khac_chuan_khong_ghi_de_bao_cao_chinh_thuc(mini_rag, tmp_path, monkeypatch, capsys):
    settings, index = mini_rag
    settings.eval_dir = tmp_path / "eval"
    settings.eval_dir.mkdir()
    _write_questions(settings.eval_dir / "questions.jsonl", _fill_doc_id(index))
    other = _write_questions(tmp_path / "khac.jsonl", _fill_doc_id(index))
    official = settings.eval_dir / "results.json"
    official.write_text('{"ban": "chinh-thuc"}', encoding="utf-8")
    monkeypatch.setattr(cli, "_settings_from_args", lambda args: settings)
    monkeypatch.setattr(cli, "_load_index", lambda s, **kw: index)

    for argv in (["--questions", str(other)], ["--k", "5"], ["--reranker", "none"]):
        assert cli.main(["eval", "--warmup", "0", *argv]) == 2, argv
        assert "--out" in capsys.readouterr().err
    assert official.read_text(encoding="utf-8") == '{"ban": "chinh-thuc"}'

    # Có --out: ghi ra chỗ khác, báo cáo chính thức giữ nguyên.
    assert cli.main(["eval", "--warmup", "0", "--k", "5", "--out", str(tmp_path / "thu")]) == 0
    assert (tmp_path / "thu" / "results.json").exists()
    assert official.read_text(encoding="utf-8") == '{"ban": "chinh-thuc"}'

    # Lệnh chuẩn không cần --out và được cập nhật báo cáo chính thức.
    assert cli.main(["eval", "--warmup", "0"]) == 0
    assert json.loads(official.read_text(encoding="utf-8"))["n_questions"] == 2


# ------------------------------------------------- re-review #33 (B), sau bc0218d
_MANIFEST_OK = {"n_chunks": 3, "n_docs": 1, "n_parents": 2, "embedder": "hashing-256"}


@pytest.mark.parametrize(
    "manifest",
    [
        {"n_chunks": 3, "n_parents": 2},  # thiếu n_docs
        {"n_chunks": "3", "n_docs": 1, "n_parents": 2},  # sai kiểu
        {"n_chunks": True, "n_docs": 1, "n_parents": 2},  # bool không phải số
        {"embedder": "hashing-256"},
        [1, 2],
    ],
)
def test_r02_evaluator_va_health_cung_tu_choi_manifest_sai_contract(tmp_path, manifest):
    """Manifest mà /health từ chối thì evaluator cũng không cấp hash (#33 R-02)."""
    from types import SimpleNamespace

    from legal_rag.api.app import _identity_from_manifest, _read_index_manifest
    from legal_rag.eval.runner import _manifest_hash

    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    health = _read_index_manifest(SimpleNamespace(index_dir=tmp_path))
    assert health == {} and _identity_from_manifest(health) == ""
    assert _manifest_hash(tmp_path) == ""


def test_r02_manifest_hop_le_cung_dinh_danh_voi_health(tmp_path):
    from types import SimpleNamespace

    from legal_rag.api.app import _identity_from_manifest, _read_index_manifest
    from legal_rag.eval.runner import _manifest_hash

    # Thứ tự key và kiểu xuống dòng không đổi định danh.
    body = json.dumps(dict(reversed(list(_MANIFEST_OK.items()))), indent=2)
    (tmp_path / "manifest.json").write_bytes(body.replace("\n", "\r\n").encode("utf-8"))
    version = _identity_from_manifest(_read_index_manifest(SimpleNamespace(index_dir=tmp_path)))
    full = _manifest_hash(tmp_path)
    assert len(version) == 12 and len(full) == 64 and full[:12] == version


@pytest.mark.parametrize(
    "var, value",
    [
        ("LEGAL_RAG_RERANKER", "none"),
        ("LEGAL_RAG_EMBEDDER", "st"),
        ("LEGAL_RAG_ARTICLE_RANKING", "false"),
        ("LEGAL_RAG_TOP_K_FINAL", "3"),
        ("LEGAL_RAG_MIN_CONFIDENCE", "0.2"),
    ],
)
def test_r04a_bien_moi_truong_doi_cau_hinh_thi_khong_ghi_de_bao_cao_chinh_thuc(
    mini_rag, tmp_path, monkeypatch, capsys, var, value
):
    """Cấu hình hiệu lực khác chuẩn qua LEGAL_RAG_* (không qua CLI) cũng phải có
    --out; báo cáo chính thức giữ nguyên (#33 R-04a)."""
    import dataclasses

    settings, index = mini_rag
    settings.eval_dir = tmp_path / "eval"
    settings.eval_dir.mkdir()
    _write_questions(settings.eval_dir / "questions.jsonl", _fill_doc_id(index))
    official = settings.eval_dir / "results.json"
    official.write_text('{"ban": "chinh-thuc"}', encoding="utf-8")
    monkeypatch.setenv(var, value)
    # Dựng lại Settings như CLI: __post_init__ đọc biến môi trường.
    monkeypatch.setattr(cli, "_settings_from_args", lambda args: dataclasses.replace(settings))
    monkeypatch.setattr(cli, "_load_index", lambda s, **kw: index)

    assert cli.main(["eval", "--warmup", "0"]) == 2
    err = capsys.readouterr().err
    assert f"{var}={value}" in err and "--out" in err
    assert official.read_text(encoding="utf-8") == '{"ban": "chinh-thuc"}'

    # Có --out: chạy được, ghi ra chỗ khác; báo cáo chính thức vẫn giữ nguyên.
    assert cli.main(["eval", "--warmup", "0", "--out", str(tmp_path / "thu")]) == 0
    assert (tmp_path / "thu" / "results.json").exists()
    assert official.read_text(encoding="utf-8") == '{"ban": "chinh-thuc"}'


def test_r04a_bien_moi_truong_trung_mac_dinh_khong_tinh_la_khac_chuan(monkeypatch):
    from legal_rag.config import default_settings
    from legal_rag.eval.protocol import env_deviations

    for var in [v for v in __import__("os").environ if v.startswith("LEGAL_RAG_")]:
        monkeypatch.delenv(var)
    monkeypatch.setenv("LEGAL_RAG_RERANKER", "heuristic")  # = mặc định
    monkeypatch.setenv("LEGAL_RAG_LOG_LEVEL", "DEBUG")  # không ảnh hưởng kết quả
    assert env_deviations(default_settings()) == []
    monkeypatch.setenv("LEGAL_RAG_RERANKER", "none")
    assert env_deviations(default_settings()) == ["LEGAL_RAG_RERANKER=none"]

