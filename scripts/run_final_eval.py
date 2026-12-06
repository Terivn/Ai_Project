"""Một lệnh sinh toàn bộ số liệu cho báo cáo cuối (W1-C6, #6).

    python scripts/run_final_eval.py                       # extractive + so sánh truy hồi
    python scripts/run_final_eval.py --out <thư mục> \\
        --candidate-index <chỉ mục candidate B2> \\
        --with-llm --gpu-usd-per-hour 0.35 --gpu-label "<nguồn đơn giá>"   # đủ mọi so sánh

Chạy trên cùng một chỉ mục và cấu hình:
- ``questions.jsonl`` (dev) → ``<out>/results.json|md`` (nguồn số chính);
- ``ood_hard``, ``robustness``, ``ambiguous`` (và ``demo_questions`` nếu có)
  → ``<out>/final/<bộ>/results.json|md``;
- bộ nào có câu có đáp án mà thiếu ``doc_id`` thì không chấm được truy hồi/trích
  dẫn: bỏ qua cả bộ và ghi lý do vào báo cáo, thay vì báo số 0 và lỗi giả.

So sánh (#6), cùng bộ câu hỏi, cùng chỉ mục (trừ mục candidate), cùng lần chạy:
- BM25 / dense / hybrid và article-level tắt/bật → ``<out>/final/compare/<cấu hình>/<bộ>/``
  (mặc định bật; ``--no-compare-retrieval`` để bỏ);
- chỉ mục baseline vs candidate (``--candidate-index``, vd. B2 ``data/index_v2``)
  → ``<out>/final/candidate/<bộ>/``;
- extractive vs LLM (``--with-llm``, LLM theo ``LEGAL_RAG_LLM_*``) → ``<out>/final/llm/<bộ>/``;
  token đo từ ``usage`` của nhà cung cấp + thời gian LLM → chi phí ước tính theo
  đơn giá nhập ở dòng lệnh (không tự tra giá).

Rồi ghi ``<out>/final_report.md|json`` (snapshot, bảng số, answer/refuse/clarify tách
riêng, CI 95%, độ trễ, fallback, phân loại lỗi, top 10, ví dụ, so sánh, chi phí, hạn
chế) và ``<out>/slide_table.md`` (bảng 1 trang cho slide). Mọi con số đọc lại từ các
``results.json`` vừa ghi.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from legal_rag.config import default_settings  # noqa: E402
from legal_rag.eval import Evaluator  # noqa: E402
from legal_rag.eval.analysis import classify, error_table  # noqa: E402
from legal_rag.eval.protocol import env_deviations  # noqa: E402
from legal_rag.index import LegalIndex  # noqa: E402

SETS = ("questions", "ood_hard", "robustness", "ambiguous", "demo_questions")
DEFAULT_LABEL = "Hybrid + article-level (mặc định)"
# (id, nhãn, method, article_ranking): đổi đúng một yếu tố so với mặc định.
RETRIEVAL_VARIANTS: tuple[tuple[str, str, str, bool], ...] = (
    ("bm25", "BM25 + article-level", "bm25", True),
    ("dense", "Dense + article-level", "dense", True),
    ("hybrid_no_article", "Hybrid, tắt article-level", "hybrid", False),
)
NO_LLM = {"", "extractive", "offline", "none"}


def _f(x, digits=3) -> str:
    return "—" if x is None else f"{x:.{digits}f}"


def _short_commit(commit: str | None) -> str:
    """12 ký tự đầu của SHA, giữ hậu tố như ``+dirty``."""
    sha, sep, rest = (commit or "").partition("+")
    return sha[:12] + sep + rest


def _sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def unscorable_reason(path: Path) -> str | None:
    """Lý do không chấm được một bộ: câu có đáp án mà thiếu ``doc_id`` (không khớp được gold)."""
    missing = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if item.get("answerable", True) and item.get("gold_articles") and not item.get("doc_id"):
            missing.append(str(item.get("id", "?")))
    if not missing:
        return None
    shown = ", ".join(missing[:5]) + (", …" if len(missing) > 5 else "")
    return (f"{len(missing)} câu có đáp án thiếu doc_id ({shown}) nên không chấm được "
            "truy hồi/trích dẫn; bỏ qua cả bộ thay vì báo số 0")


def _run_sets(evaluator: Evaluator, *, eval_dir: Path, target, warmup: int, k: int, progress: bool,
              method: str = "hybrid", skipped: dict[str, str] | None = None) -> dict:
    """Chạy mọi bộ chấm được bằng ``evaluator``; ``target(name)`` trả thư mục ghi của từng bộ."""
    reports: dict[str, dict] = {}
    for name in SETS:
        path = eval_dir / f"{name}.jsonl"
        if not path.exists():
            continue
        reason = unscorable_reason(path)
        if reason:
            if skipped is not None:
                skipped[name] = reason
            continue
        reports[name] = evaluator.run(path, out_dir=target(name), k=k, progress=progress,
                                      warmup=warmup, method=method)
    return reports


def run(settings, *, eval_dir: Path, out_dir: Path, warmup: int, k: int, progress: bool,
        skipped: dict[str, str] | None = None, evaluator: Evaluator | None = None) -> dict:
    """Lần chạy chính: dev → ``out_dir``, các bộ khác → ``out_dir/final/<bộ>``."""
    if evaluator is None:
        evaluator = Evaluator(settings, index=LegalIndex.load(settings))
    return _run_sets(
        evaluator, eval_dir=eval_dir, warmup=warmup, k=k, progress=progress, skipped=skipped,
        target=lambda name: out_dir if name == "questions" else out_dir / "final" / name,
    )


def run_retrieval_variants(evaluator: Evaluator, *, eval_dir: Path, out_dir: Path, warmup: int,
                           k: int, progress: bool) -> dict[str, dict]:
    """BM25 / dense / tắt article-level trên **cùng** chỉ mục và evaluator của lần chạy chính.

    ``article_ranking`` được đọc lại ở mỗi lần truy hồi từ ``Settings`` dùng chung
    với chỉ mục, nên chỉ cần gán tạm rồi khôi phục (kể cả khi lỗi).
    """
    settings = evaluator.index.settings
    original = settings.article_ranking
    out: dict[str, dict] = {}
    try:
        for vid, _label, method, article in RETRIEVAL_VARIANTS:
            settings.article_ranking = article
            out[vid] = _run_sets(
                evaluator, eval_dir=eval_dir, warmup=warmup, k=k, progress=progress, method=method,
                target=lambda name, vid=vid: out_dir / "final" / "compare" / vid / name,
            )
    finally:
        settings.article_ranking = original
    return out


def run_candidate(settings, index_dir: Path, *, eval_dir: Path, out_dir: Path, warmup: int, k: int,
                  progress: bool) -> tuple[dict, dict]:
    """Cấu hình mặc định trên chỉ mục candidate (vd. B2); trả (reports, thông tin chỉ mục)."""
    cand = copy.copy(settings)  # copy.copy: không chạy lại __post_init__ (biến LEGAL_RAG_*)
    cand.index_dir = Path(index_dir).resolve()
    evaluator = Evaluator(cand, index=LegalIndex.load(cand))
    reports = _run_sets(
        evaluator, eval_dir=eval_dir, warmup=warmup, k=k, progress=progress,
        target=lambda name: out_dir / "final" / "candidate" / name,
    )
    return reports, index_info(cand.index_dir)


def index_info(index_dir: Path) -> dict:
    """Định danh một chỉ mục từ manifest của nó (không suy đoán trường thiếu)."""
    manifest_path = Path(index_dir) / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        manifest = {}
    keep = ("n_chunks", "n_docs", "n_parents", "embedder", "doc2query", "corpus_sha256",
            "git_commit", "build_time", "token_stats", "config_snapshot")
    return {
        "path": Path(index_dir).name,
        "manifest_sha256": _sha256(manifest_path),
        **{key: manifest[key] for key in keep if key in manifest},
    }


def llm_settings_error(llm_settings) -> str | None:
    """Lý do không chạy được ``--with-llm`` (kiểm tra **trước** khi chạy bất cứ gì)."""
    provider = (llm_settings.llm_provider or "").strip().lower()
    if provider in NO_LLM:
        return ("--with-llm cần LLM thật: đặt LEGAL_RAG_LLM_PROVIDER (openai/ollama) và "
                "LEGAL_RAG_LLM_MODEL/LEGAL_RAG_LLM_BASE_URL")
    return None


def run_llm(llm_settings, index, *, eval_dir: Path, out_dir: Path, warmup: int, k: int,
            progress: bool, llm=None) -> dict:
    """Chế độ LLM trên cùng chỉ mục/cấu hình truy hồi với lần chạy extractive chính."""
    evaluator = Evaluator(llm_settings, index=index)
    if llm is not None:  # test: LLM giả
        evaluator.answerer.llm = llm
    client = evaluator.answerer.llm
    if client is None:
        raise RuntimeError("Không dựng được client LLM từ cấu hình hiện tại")
    if getattr(client, "config_error", ""):
        raise RuntimeError(client.config_error)
    return _run_sets(
        evaluator, eval_dir=eval_dir, warmup=warmup, k=k, progress=progress,
        target=lambda name: out_dir / "final" / "llm" / name,
    )


def environment() -> dict:
    env = {
        "python": platform.python_version(),
        "platform": platform.platform(terse=True),
        "cpu_count": os.cpu_count(),
    }
    try:
        import torch  # tuỳ chọn, chỉ để ghi môi trường
    except (ImportError, OSError):  # thiếu torch hoặc DLL bị chặn (Windows)
        return env
    env["torch"] = torch.__version__
    env["cuda"] = bool(torch.cuda.is_available())
    if env["cuda"]:
        env["gpu"] = torch.cuda.get_device_name(0)
    return env


# ------------------------------------------------------------------ tổng hợp
def _behavior_text(rep: dict) -> str:
    beh = rep.get("behavior") or {}
    return "; ".join(f"{b} {e['correct']}/{e['n']}" for b, e in beh.items()) or "—"


def _behavior_correct(rep: dict) -> tuple[int, int]:
    beh = (rep.get("behavior") or {}).values()
    return sum(e["correct"] for e in beh), sum(e["n"] for e in beh)


def set_metrics(rep: dict, k: int = 10) -> dict:
    """Các số dùng để so sánh một bộ giữa hai cấu hình (đọc từ results.json)."""
    has = bool(rep.get("n_answerable"))
    r, c, j = rep.get("retrieval") or {}, rep.get("citations") or {}, rep.get("joint") or {}
    ok, n = _behavior_correct(rep)
    claims = rep.get("claims") or {}
    gen = rep.get("generation") or {}
    lat = rep.get("latency_ms") or {}
    return {
        "n": rep.get("n_questions"),
        "recall": r.get(f"recall@{k}") if has else None,
        "mrr": r.get(f"mrr@{k}") if has else None,
        "hit1": r.get("hit@1") if has else None,
        "citation_f1": c.get("f1") if has else None,
        "joint_strict": j.get("joint_strict") if has else None,
        "behavior": _behavior_text(rep),
        "behavior_correct": ok,
        "behavior_n": n,
        "claim_support": claims.get("claim_support") if claims else None,
        "llm_used": gen.get("llm_used", 0),
        "llm_fallback": gen.get("llm_fallback_count", 0),
        "p50": lat.get("p50"),
        "p95": lat.get("p95"),
    }


def _same_retrieval(a: dict, b: dict) -> tuple[int, int]:
    """Số câu có danh sách truy hồi giống hệt nhau giữa hai lần chạy cùng bộ."""
    ra = {q["id"]: q.get("retrieved") for q in a.get("per_question", [])}
    rb = {q["id"]: q.get("retrieved") for q in b.get("per_question", [])}
    common = [i for i in ra if i in rb]
    return sum(1 for i in common if ra[i] == rb[i]), len(common)


def compare_retrieval(reports: dict, variants: dict, k: int = 10) -> dict:
    rows = []
    for name, rep in reports.items():
        rows.append({"set": name, "config": "default", "label": DEFAULT_LABEL, **set_metrics(rep, k)})
        for vid, label, _m, _a in RETRIEVAL_VARIANTS:
            vrep = (variants.get(vid) or {}).get(name)
            if vrep:
                rows.append({"set": name, "config": vid, "label": label, **set_metrics(vrep, k)})
    return {"rows": rows}


def compare_candidate(reports: dict, cand_reports: dict, cand_info: dict, base_info: dict,
                      k: int = 10) -> dict:
    rows = []
    for name, rep in reports.items():
        crep = cand_reports.get(name)
        if not crep:
            continue
        rows.append({"set": name, "index": "baseline", **set_metrics(rep, k)})
        rows.append({"set": name, "index": "candidate", **set_metrics(crep, k)})
    return {"baseline": base_info, "candidate": cand_info, "rows": rows}


def compare_llm(reports: dict, llm_reports: dict, k: int = 10) -> dict:
    rows, same = [], {}
    for name, rep in reports.items():
        lrep = llm_reports.get(name)
        if not lrep:
            continue
        rows.append({"set": name, "mode": "extractive", **set_metrics(rep, k)})
        rows.append({"set": name, "mode": "llm", **set_metrics(lrep, k)})
        same[name] = list(_same_retrieval(rep, lrep))
    first = next(iter(llm_reports.values()), {})
    return {"llm": (first.get("settings") or {}).get("llm"), "rows": rows, "same_retrieval": same}


def estimate_cost(reports: dict, llm_reports: dict, params: dict | None) -> dict:
    """Chi phí ước tính từ **token và thời gian đo được** × đơn giá nhập ở dòng lệnh.

    - API: (token vào × giá vào + token ra × giá ra) cho mỗi lần gọi LLM;
    - tự host: thời gian LLM đo được × giá GPU/giờ (một luồng, không batch, chỉ
      tính GPU — không gồm VM/CPU/lưu trữ);
    - extractive: không gọi LLM; chỉ ghi thời gian xử lý đo được.
    Quy về 1.000 câu hỏi theo tỷ lệ câu có gọi LLM quan sát được.
    """
    params = dict(params or {})
    n_q = sum(r.get("n_questions", 0) for r in llm_reports.values())
    calls = prompt = completion = without = 0
    llm_ms = 0.0
    for rep in llm_reports.values():
        tok = (rep.get("generation") or {}).get("llm_tokens") or {}
        calls += tok.get("n_calls", 0)
        without += tok.get("n_calls_without_usage", 0)
        prompt += tok.get("prompt_total", 0)
        completion += tok.get("completion_total", 0)
        llm_ms += sum(float(q.get("llm_total_ms") or 0.0) for q in rep.get("per_question", []))
    ext_ms = [float(q.get("latency_ms") or 0.0) for rep in reports.values() for q in rep.get("per_question", [])]
    out = {
        "n_questions": n_q,
        "n_llm_calls": calls,
        "n_llm_calls_without_usage": without,
        "prompt_tokens_total": prompt,
        "completion_tokens_total": completion,
        "prompt_tokens_per_call": round(prompt / calls, 1) if calls else None,
        "completion_tokens_per_call": round(completion / calls, 1) if calls else None,
        "llm_seconds_per_question": round(llm_ms / 1000 / n_q, 3) if n_q else None,
        "extractive_ms_per_question": round(sum(ext_ms) / len(ext_ms), 2) if ext_ms else None,
        "params": params,
        "api_usd_per_1000": None,
        "gpu_usd_per_1000": None,
    }
    price_in, price_out = params.get("price_in") or 0.0, params.get("price_out") or 0.0
    if calls and n_q and (price_in or price_out) and not without:
        per_call = (prompt / calls * price_in + completion / calls * price_out) / 1e6
        out["api_usd_per_1000"] = round(per_call * calls / n_q * 1000, 4)
    gpu = params.get("gpu_usd_per_hour") or 0.0
    if gpu and out["llm_seconds_per_question"] is not None:
        out["gpu_usd_per_1000"] = round(out["llm_seconds_per_question"] * gpu / 3600 * 1000, 4)
    return out


def summarize(reports: dict[str, dict], k: int = 10, skipped: dict[str, str] | None = None, *,
              variants: dict | None = None, candidate: tuple[dict, dict] | None = None,
              llm_reports: dict | None = None, cost_params: dict | None = None,
              extra_snapshot: dict | None = None, command: str = "") -> dict:
    dev = reports.get("questions") or next(iter(reports.values()))
    rows = [(name, row) for name, rep in reports.items() for row in rep["per_question"]]
    correct = [(n, r) for n, r in rows if classify(r, k) is None]
    wrong = [(n, r) for n, r in rows if classify(r, k) is not None]
    examples = []
    for n, r in correct[:3] + wrong[:2]:
        examples.append(
            {"set": n, "id": r["id"], "question": r["question"], "correct": classify(r, k) is None,
             "label": classify(r, k), "answer": (r.get("answer") or "")[:300],
             "cited": [c.get("article_no") for c in r.get("citations") or []], "gold": r.get("gold_articles")}
        )
    snapshot = {
        "generated_at": dev.get("generated_at"),
        "git_commit": dev.get("git_commit"),
        "index_manifest_hash": dev.get("index_manifest_hash"),
        "git_state": (dev.get("git") or {}).get("state"),
        "mode": (dev.get("settings") or {}).get("mode"),
        # Embedder của chỉ mục **đã nạp** (cấu hình "auto" có thể rơi về hashing),
        # kèm dense bật/tắt — cùng cách ghi với results.md của #1 (review #33 R-03).
        "embedder": (dev.get("index") or {}).get("embedder")
        or (dev.get("settings") or {}).get("embedder"),
        "dense": (dev.get("index") or {}).get("dense"),
        "llm": (dev.get("settings") or {}).get("llm"),
        "warmup": dev.get("warmup"),
        "n_chunks": (dev.get("index") or {}).get("chunks"),
        "config": dev.get("settings"),
    }
    snapshot.update(extra_snapshot or {})
    comparisons: dict = {"retrieval": None, "candidate": None, "llm": None}
    if variants:
        comparisons["retrieval"] = compare_retrieval(reports, variants, k)
    if candidate:
        cand_reports, cand_info = candidate
        base_info = {"path": "data/index", "manifest_sha256": dev.get("index_manifest_hash"),
                     "n_chunks": snapshot.get("n_chunks"), "embedder": snapshot.get("embedder")}
        comparisons["candidate"] = compare_candidate(reports, cand_reports, cand_info, base_info, k)
    if llm_reports:
        comparisons["llm"] = compare_llm(reports, llm_reports, k)
    return {
        "command": command,
        "snapshot": snapshot,
        "sets": {
            name: {
                "n_questions": rep["n_questions"],
                "dataset_sha256": (rep.get("dataset") or {}).get("sha256", "")[:16],
                "retrieval": rep["retrieval"] if rep["n_answerable"] else None,
                "citations": rep["citations"] if rep["n_answerable"] else None,
                "joint": rep.get("joint") if rep["n_answerable"] else None,
                "ci95": rep.get("ci95") if rep["n_answerable"] else None,
                "behavior": rep.get("behavior"),
                "latency_ms": rep["latency_ms"],
                "generation": rep.get("generation"),
                "claims": rep.get("claims"),
            }
            for name, rep in reports.items()
        },
        "skipped": dict(skipped or {}),
        "errors": error_table(rows, k=k),
        "examples": examples,
        "comparisons": comparisons,
        "cost": estimate_cost(reports, llm_reports, cost_params) if llm_reports else None,
    }


# ------------------------------------------------------------------ markdown
def _metric_cells(m: dict) -> str:
    lat = "—" if m.get("p50") is None else f"{m['p50']:.0f} / {m['p95']:.0f}"
    return (f"{_f(m.get('recall'))} | {_f(m.get('mrr'))} | {_f(m.get('hit1'))} | {_f(m.get('citation_f1'))} | "
            f"{_f(m.get('joint_strict'))} | {m.get('behavior', '—')} | {lat}")


NOT_RUN = "Chưa chạy trong lần này"


def _comparison_md(summary: dict, k: int) -> list[str]:
    comp = summary.get("comparisons") or {}
    head = (f"| Bộ | {{col}} | Recall@{k} | MRR@{k} | Hit@1 | Citation F1 | joint_strict | "
            "Hành vi đúng | p50 / p95 (ms) |")
    sep = "|---|---|---:|---:|---:|---:|---:|---|---|"
    lines = ["", "## So sánh", "",
             "Cùng bộ câu hỏi và cùng lần chạy; mỗi dòng đổi đúng một yếu tố so với cấu hình mặc định.",
             "", "### BM25 / dense / hybrid và article-level tắt/bật", ""]
    retr = comp.get("retrieval")
    if retr and summary["snapshot"].get("dense") is False:
        lines += ["> **Dense search tắt trong lần chạy này** (embedder lúc chạy khác lúc build chỉ mục), nên "
                  "dòng Dense không có ý nghĩa và Hybrid thực chất chỉ còn BM25.", ""]
    if retr:
        lines += ["Độ trễ các cấu hình đo tuần tự trong cùng tiến trình (model đã nạp).", "",
                  head.format(col="Cấu hình"), sep]
        lines += [f"| {r['set']} | {r['label']} | {_metric_cells(r)} |" for r in retr["rows"]]
    else:
        lines.append(f"{NOT_RUN} (`--no-compare-retrieval`).")
    lines += ["", "### Chỉ mục baseline vs candidate", ""]
    cand = comp.get("candidate")
    if cand:
        b, c = cand["baseline"], cand["candidate"]
        lines += [
            f"- Baseline `{b.get('path')}`: {b.get('n_chunks')} chunk, manifest `{(b.get('manifest_sha256') or '')[:16]}`.",
            (f"- Candidate `{c.get('path')}`: {c.get('n_chunks')} chunk, {c.get('n_parents', '—')} parent, "
             f"manifest `{(c.get('manifest_sha256') or '')[:16]}`, corpus `{(c.get('corpus_sha256') or '—')[:16]}`, "
             f"embedder `{c.get('embedder', '—')}`, build tại commit `{_short_commit(c.get('git_commit')) or '—'}`."),
            "", head.format(col="Chỉ mục"), sep,
        ]
        lines += [f"| {r['set']} | {r['index']} | {_metric_cells(r)} |" for r in cand["rows"]]
    else:
        lines.append(f"{NOT_RUN}: cần `--candidate-index <thư mục>` (chỉ mục candidate không nằm trong repo).")
    lines += ["", "### Extractive vs LLM", ""]
    llm = comp.get("llm")
    if llm:
        lines += [f"LLM: `{llm.get('llm')}`. Cùng chỉ mục và cấu hình truy hồi; truy hồi giống hệt ở "
                  + ", ".join(f"{s} {a}/{n}" for s, (a, n) in llm["same_retrieval"].items()) + " câu.", "",
                  (f"| Bộ | Chế độ | Recall@{k} | Citation F1 | joint_strict | claim_support TB | Hành vi đúng | "
                   "LLM trả lời / fallback | p50 / p95 (ms) |"),
                  "|---|---|---:|---:|---:|---:|---|---|---|"]
        for r in llm["rows"]:
            lat = "—" if r.get("p50") is None else f"{r['p50']:.0f} / {r['p95']:.0f}"
            lines.append(
                f"| {r['set']} | {r['mode']} | {_f(r.get('recall'))} | {_f(r.get('citation_f1'))} | "
                f"{_f(r.get('joint_strict'))} | {_f(r.get('claim_support'))} | {r['behavior']} | "
                f"{r['llm_used']} / {r['llm_fallback']} | {lat} |"
            )
    else:
        lines.append(f"{NOT_RUN}: cần `--with-llm` và LLM thật (`LEGAL_RAG_LLM_*`).")
    return lines


def _cost_md(summary: dict) -> list[str]:
    cost = summary.get("cost")
    lines = ["", "## Chi phí ước tính", ""]
    if not cost:
        return lines + [f"{NOT_RUN}: cần `--with-llm` để đo token và thời gian LLM."]
    p = cost["params"]
    lines += [
        ("Token và thời gian là số **đo được** trong lần chạy LLM ở trên; tiền là **ước tính** = số đo × đơn giá "
         "nhập ở dòng lệnh, quy về 1.000 câu theo tỷ lệ câu có gọi LLM quan sát được."),
        "",
        "| Mục | Giá trị |", "|---|---|",
        f"| Câu hỏi / lần gọi LLM | {cost['n_questions']} / {cost['n_llm_calls']} |",
        f"| Lần gọi không có `usage` (không đo được token) | {cost['n_llm_calls_without_usage']} |",
        (f"| Token vào / ra mỗi lần gọi (TB) | {cost['prompt_tokens_per_call'] or '—'} / "
         f"{cost['completion_tokens_per_call'] or '—'} |"),
        f"| Token vào / ra tổng | {cost['prompt_tokens_total']} / {cost['completion_tokens_total']} |",
        f"| Thời gian LLM mỗi câu (s, TB) | {_f(cost['llm_seconds_per_question'], 2)} |",
        f"| Extractive: thời gian mỗi câu (ms, TB) | {_f(cost['extractive_ms_per_question'], 1)} |",
    ]
    if cost["gpu_usd_per_1000"] is not None:
        lines.append(f"| Tự host, GPU {p.get('gpu_usd_per_hour')} USD/giờ ({p.get('gpu_label') or 'không ghi nguồn'}) "
                     f"| **{cost['gpu_usd_per_1000']:.4f} USD / 1.000 câu** |")
    if cost["api_usd_per_1000"] is not None:
        lines.append(f"| API {p.get('price_in')}/{p.get('price_out')} USD mỗi 1M token vào/ra "
                     f"({p.get('price_label') or 'không ghi nguồn'}) | **{cost['api_usd_per_1000']:.4f} USD / 1.000 câu** |")
    if cost["gpu_usd_per_1000"] is None and cost["api_usd_per_1000"] is None:
        lines.append("| Tiền | chưa nhập đơn giá (`--gpu-usd-per-hour`, `--price-in/--price-out`) |")
    lines += ["", ("Giả định: một luồng, không batch; giá GPU chỉ gồm GPU (không gồm VM/CPU/lưu trữ); "
                   "extractive không gọi LLM nên không có chi phí token.")]
    return lines


def to_markdown(summary: dict, k: int = 10) -> str:
    snap = summary["snapshot"]
    lines = [
        "# Báo cáo đánh giá cuối (W1-C6)",
        "",
        "Sinh bởi `" + (summary.get("command") or "python scripts/run_final_eval.py") + "`; mọi số đọc từ "
        "`results.json` của cùng lần chạy (`results.json` cho dev, `final/<bộ>/results.json` cho các bộ khác, "
        "`final/compare|candidate|llm/...` cho các so sánh).",
        "",
        "## Snapshot",
        "",
        "| Mục | Giá trị |",
        "|---|---|",
    ]
    for key, label in (
        ("generated_at", "Thời điểm chạy (UTC)"), ("git_commit", "Git commit"),
        ("git_state", "Trạng thái git"),
        ("index_manifest_hash", "sha256 manifest chỉ mục"), ("n_chunks", "Số chunk"),
        ("corpus_sha256", "sha256 corpus (`chunks.jsonl`)"),
        ("embedder", "Embedder của chỉ mục đã nạp"), ("dense", "Dense search"),
        ("mode", "Chế độ trả lời"), ("llm", "LLM"), ("warmup", "Warmup"),
    ):
        if key not in snap:
            continue
        value = snap.get(key)
        if key in ("index_manifest_hash", "corpus_sha256") and value:
            value = value[:16]
        lines.append(f"| {label} | `{value}` |")
    cfg = snap.get("config") or {}
    if cfg:
        shown = ", ".join(f"{k_}={v}" for k_, v in cfg.items() if k_ not in ("mode", "llm"))
        lines.append(f"| Cấu hình | `{shown}` |")
    env = snap.get("environment") or {}
    if env:
        lines.append("| Môi trường | `" + ", ".join(f"{k_}={v}" for k_, v in env.items()) + "` |")
    if summary.get("skipped"):
        lines += ["", "## Bộ bị bỏ qua", ""]
        lines += [f"- `{name}`: {why}." for name, why in summary["skipped"].items()]
    lines += ["", "## Truy hồi và trích dẫn (câu có đáp án)", "",
              f"| Bộ | n | Recall@{k} | MRR@{k} | Hit@1 | Citation F1 | joint_proxy | joint_strict |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, s in summary["sets"].items():
        if not s["retrieval"]:
            continue
        r, c, j = s["retrieval"], s["citations"], s["joint"] or {}
        lines.append(
            f"| {name} | {s['n_questions']} | {_f(r.get(f'recall@{k}'))} | {_f(r.get(f'mrr@{k}'))} | "
            f"{_f(r.get('hit@1'))} | {_f(c.get('f1'))} | {_f(j.get('joint_proxy'))} | {_f(j.get('joint_strict'))} |"
        )
    dev = summary["sets"].get("questions")
    if dev and dev.get("ci95"):
        lines += ["", "CI 95% (bootstrap, bộ dev): " + "; ".join(
            f"{m} [{lo:.3f}, {hi:.3f}]" for m, (lo, hi) in dev["ci95"].items())]
    lines += ["", "## Hành vi theo từng bộ (answer / refuse / clarify tách riêng)", "",
              "| Bộ | Hành vi mong đợi | n | Đúng | Tỷ lệ |", "|---|---|---:|---:|---:|"]
    for name, s in summary["sets"].items():
        for beh, e in (s.get("behavior") or {}).items():
            lines.append(f"| {name} | {beh} | {e['n']} | {e['correct']} | {e['accuracy']:.3f} |")
    lines += ["", "## Độ trễ và chế độ sinh", "",
              "| Bộ | p50 / p95 tổng (ms) | p95 truy hồi (ms) | p95 sinh (ms) | LLM dùng | Fallback |",
              "|---|---|---:|---:|---:|---:|"]
    for name, s in summary["sets"].items():
        lat, gen = s["latency_ms"], s.get("generation") or {}
        lines.append(
            f"| {name} | {lat['p50']:.1f} / {lat['p95']:.1f} | {(lat.get('retrieval') or {}).get('p95', 0):.1f} | "
            f"{(lat.get('generation') or {}).get('p95', 0):.1f} | {gen.get('llm_used', 0)} | {gen.get('llm_fallback', 0)} |"
        )
    err = summary["errors"]
    lines += ["", f"## Phân loại lỗi ({err['n_errors']} câu sai trên mọi bộ)", "", "| Loại lỗi | Số câu |", "|---|---:|"]
    lines += [f"| {lab} | {n} |" for lab, n in err["counts"].items()]
    lines += ["", "### Top 10 lỗi (xếp theo mức nặng)", "",
              "| Bộ | ID | Loại | Câu hỏi | Gold | Top-3 truy hồi | Đã trích |", "|---|---|---|---|---|---|---|"]
    for e in err["top"]:
        q = e["question"].replace("|", "/")[:80]
        lines.append(f"| {e['set']} | {e['id']} | {e['label']} | {q} | {', '.join(e['gold']) or '—'} | "
                     f"{', '.join(map(str, e['top_retrieved'])) or '—'} | {', '.join(map(str, e['cited'])) or '—'} |")
    lines += ["", "## Ví dụ định tính", ""]
    for ex in summary["examples"]:
        tag = "ĐÚNG" if ex["correct"] else f"SAI ({ex['label']})"
        lines += [f"**{ex['set']} / {ex['id']} — {tag}.** {ex['question']}", "",
                  f"> {ex['answer'].strip().replace(chr(10), ' ')}", ""]
    lines += _comparison_md(summary, k)
    lines += _cost_md(summary)
    lines += ["", "## Hạn chế", "",
              "- Chỉ 7 luật; bộ dev 25 câu có đáp án, vừa dùng chọn cấu hình vừa báo cáo (CI rộng).",
              "- Không có bộ test độc lập: bộ ngoài YuITC/BKAI chưa xác minh được quyền sử dụng nên không dùng (B5, #19).",
              "- Bộ OOD/robustness/ambiguous/demo do nhóm tự soạn; chưa có đánh giá thủ công quy mô lớn.",
              "- Thước đo trích dẫn và claim_support là heuristic; không đo được diễn giải sai về nghĩa.",
              "- So sánh chỉ là một lần chạy cho mỗi cấu hình; chênh lệch nhỏ trên bộ vài chục câu có thể là nhiễu.",
              "- Chi phí là ước tính từ token/thời gian đo được × đơn giá giả định, không phải hoá đơn.", ""]
    return "\n".join(lines)


def to_slide(summary: dict, k: int = 10) -> str:
    """Bảng 1 trang cho slide: chỉ các số chính, đọc từ cùng ``summary``."""
    snap = summary["snapshot"]
    lines = ["# Kết quả đánh giá — bảng 1 trang", "",
             (f"Commit `{_short_commit(snap.get('git_commit'))}` · chỉ mục `{(snap.get('index_manifest_hash') or '')[:12]}` "
              f"({snap.get('n_chunks')} chunk, {snap.get('embedder')}) · {snap.get('generated_at')} · "
              "nguồn: `final_report.json`."), "",
             "| Bộ | n | Hit@1 | Citation F1 | joint_strict | Hành vi đúng |", "|---|---:|---:|---:|---:|---|"]
    for name, s in summary["sets"].items():
        r, c, j = s.get("retrieval") or {}, s.get("citations") or {}, s.get("joint") or {}
        beh = "; ".join(f"{b} {e['correct']}/{e['n']}" for b, e in (s.get("behavior") or {}).items())
        lines.append(f"| {name} | {s['n_questions']} | {_f(r.get('hit@1') if r else None)} | "
                     f"{_f(c.get('f1') if c else None)} | {_f(j.get('joint_strict') if j else None)} | {beh} |")
    comp = summary.get("comparisons") or {}
    lines += ["", "**So sánh trên bộ dev** (joint_strict · Hit@1):", ""]

    def dev_row(rows, key, value):
        return next((r for r in rows if r["set"] == "questions" and r.get(key) == value), None)

    retr = comp.get("retrieval")
    if retr:
        parts = [f"{r['label']} {_f(r['joint_strict'])} · {_f(r['hit1'])}"
                 for r in retr["rows"] if r["set"] == "questions"]
        lines.append("- Truy hồi: " + "; ".join(parts) + ".")
    cand = comp.get("candidate")
    if cand:
        b, c = dev_row(cand["rows"], "index", "baseline"), dev_row(cand["rows"], "index", "candidate")
        if b and c:
            name = cand["candidate"].get("path") or "candidate"
            lines.append(f"- Chỉ mục: baseline {_f(b['joint_strict'])} · {_f(b['hit1'])}; "
                         f"candidate `{name}` {_f(c['joint_strict'])} · {_f(c['hit1'])}.")
    llm = comp.get("llm")
    if llm:
        e, m = dev_row(llm["rows"], "mode", "extractive"), dev_row(llm["rows"], "mode", "llm")
        if e and m:
            lines.append(f"- Sinh: extractive {_f(e['joint_strict'])} (p50 {e['p50']:.0f} ms); "
                         f"LLM {_f(m['joint_strict'])} (p50 {m['p50']:.0f} ms, fallback {m['llm_fallback']}).")
    cost = summary.get("cost")
    if cost and (cost.get("gpu_usd_per_1000") is not None or cost.get("api_usd_per_1000") is not None):
        parts = []
        if cost.get("gpu_usd_per_1000") is not None:
            parts.append(f"tự host ≈ {cost['gpu_usd_per_1000']:.2f} USD")
        if cost.get("api_usd_per_1000") is not None:
            parts.append(f"API ≈ {cost['api_usd_per_1000']:.2f} USD")
        lines.append("- Chi phí LLM ước tính / 1.000 câu: " + "; ".join(parts) + "; extractive không tốn token.")
    err = summary["errors"]
    top = sorted(err["counts"].items(), key=lambda kv: -kv[1])[:3]
    lines += ["", f"**Lỗi:** {err['n_errors']} câu sai; nhiều nhất: " + "; ".join(f"{lab} {n}" for lab, n in top) + ".",
              "", ("**Giới hạn:** 7 luật; dev 25 câu có đáp án; bộ khó do nhóm tự soạn; không có bộ test độc lập; "
                   "thước đo trích dẫn là heuristic."), ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", default=None, help="thư mục ghi kết quả (mặc định data/eval)")
    ap.add_argument("--llm", action="store_true",
                    help="chạy chính bằng chế độ LLM (khác chuẩn, cần --out); so sánh thì dùng --with-llm")
    ap.add_argument("--no-compare-retrieval", action="store_true", help="bỏ so sánh BM25/dense/article-level")
    ap.add_argument("--candidate-index", default=None, help="chỉ mục candidate để so với baseline (vd. B2)")
    ap.add_argument("--with-llm", action="store_true",
                    help="thêm lần chạy LLM (theo LEGAL_RAG_LLM_*) để so sánh với extractive + chi phí")
    ap.add_argument("--price-in", type=float, default=0.0, help="USD / 1M token vào (API tham chiếu)")
    ap.add_argument("--price-out", type=float, default=0.0, help="USD / 1M token ra (API tham chiếu)")
    ap.add_argument("--price-label", default="", help="nguồn/ngày của đơn giá API")
    ap.add_argument("--gpu-usd-per-hour", type=float, default=0.0, help="đơn giá GPU tự host (USD/giờ)")
    ap.add_argument("--gpu-label", default="", help="nguồn/ngày của đơn giá GPU")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    settings = default_settings()
    # Cùng quy ước với `python -m legal_rag eval` (#1, review #33 R-04/R-04a): chỉ
    # lần chạy chuẩn (extractive, k=10, không biến LEGAL_RAG_* nào đổi tham số quyết
    # định kết quả) mới ghi vào data/eval/ chính thức khi không có --out.
    deviations = [flag for flag, on in (("--llm", args.llm), (f"--k {args.k}", args.k != 10)) if on]
    deviations += env_deviations(settings)
    if deviations and not args.out:
        print(
            "Lần chạy này khác lệnh chuẩn (" + ", ".join(deviations) + ") nên không ghi đè "
            "báo cáo chính thức trong data/eval/. Thêm --out <thư mục>.",
            file=sys.stderr,
        )
        return 2
    llm_settings = copy.copy(settings)  # giữ cấu hình LLM trước khi ép extractive
    if args.with_llm:
        if args.llm:
            print("--with-llm so sánh với lần chạy extractive chính; không dùng cùng --llm.", file=sys.stderr)
            return 2
        why = llm_settings_error(llm_settings)
        if why:
            print(why, file=sys.stderr)
            return 2
    if args.candidate_index and not (Path(args.candidate_index) / "manifest.json").exists():
        print(f"Không thấy chỉ mục candidate: {args.candidate_index}/manifest.json", file=sys.stderr)
        return 2
    if not args.llm:
        settings.llm_provider = "extractive"
    eval_dir = settings.eval_dir
    out_dir = Path(args.out) if args.out else eval_dir
    progress = not args.quiet
    index = LegalIndex.load(settings)
    evaluator = Evaluator(settings, index=index)
    skipped: dict[str, str] = {}
    reports = run(settings, eval_dir=eval_dir, out_dir=out_dir, warmup=args.warmup, k=args.k,
                  progress=progress, skipped=skipped, evaluator=evaluator)
    for name, why in skipped.items():
        print(f"• Bỏ qua {name}: {why}")
    variants = None
    if not args.no_compare_retrieval:
        print("• So sánh truy hồi: " + ", ".join(label for _i, label, _m, _a in RETRIEVAL_VARIANTS))
        variants = run_retrieval_variants(evaluator, eval_dir=eval_dir, out_dir=out_dir, warmup=args.warmup,
                                          k=args.k, progress=progress)
    candidate = None
    if args.candidate_index:
        print(f"• Chỉ mục candidate: {args.candidate_index}")
        candidate = run_candidate(settings, Path(args.candidate_index), eval_dir=eval_dir, out_dir=out_dir,
                                  warmup=args.warmup, k=args.k, progress=progress)
    llm_reports = None
    if args.with_llm:
        print(f"• LLM: {llm_settings.llm_provider} / {llm_settings.llm_model}")
        llm_reports = run_llm(llm_settings, index, eval_dir=eval_dir, out_dir=out_dir, warmup=args.warmup,
                              k=args.k, progress=progress)
    cost_params = {"price_in": args.price_in, "price_out": args.price_out, "price_label": args.price_label,
                   "gpu_usd_per_hour": args.gpu_usd_per_hour, "gpu_label": args.gpu_label}
    command = "python scripts/run_final_eval.py " + " ".join(
        a if " " not in a else f'"{a}"' for a in (argv if argv is not None else sys.argv[1:]))
    summary = summarize(
        reports, k=args.k, skipped=skipped, variants=variants, candidate=candidate, llm_reports=llm_reports,
        cost_params=cost_params, command=command.strip(),
        extra_snapshot={"corpus_sha256": _sha256(settings.chunks_path), "environment": environment()},
    )
    (out_dir / "final_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "final_report.md").write_text(to_markdown(summary, k=args.k), encoding="utf-8")
    (out_dir / "slide_table.md").write_text(to_slide(summary, k=args.k), encoding="utf-8")
    print(f"• Báo cáo: {out_dir / 'final_report.md'}")
    print(f"• Bảng 1 trang: {out_dir / 'slide_table.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
