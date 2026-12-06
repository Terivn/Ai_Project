"""Một lệnh sinh toàn bộ số liệu cho báo cáo cuối (W1-C6, #6).

    python scripts/run_final_eval.py                 # extractive, warmup 3
    python scripts/run_final_eval.py --llm           # đo thêm chế độ LLM (cần key)

Chạy trên cùng một chỉ mục và cấu hình:
- ``questions.jsonl`` (dev) → ``data/eval/results.json|md`` (nguồn số chính);
- ``ood_hard``, ``robustness``, ``ambiguous`` (và ``demo_questions`` nếu có)
  → ``data/eval/final/<bộ>/results.json|md``;
- bộ nào có câu có đáp án mà thiếu ``doc_id`` thì không chấm được truy hồi/trích
  dẫn: bỏ qua cả bộ và ghi lý do vào báo cáo, thay vì báo số 0 và lỗi giả;
rồi ghi ``data/eval/final_report.md|json``: snapshot, bảng số theo từng bộ,
answer/refuse/clarify tách riêng, CI 95%, độ trễ tách truy hồi/sinh, số câu
fallback, phân loại lỗi và top 10 lỗi, ví dụ định tính đúng/sai.

Mọi con số trong báo cáo đọc lại từ các ``results.json`` vừa ghi.
"""

from __future__ import annotations

import argparse
import json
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


def _f(x, digits=3) -> str:
    return "—" if x is None else f"{x:.{digits}f}"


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


def run(settings, *, eval_dir: Path, out_dir: Path, warmup: int, k: int, progress: bool,
        skipped: dict[str, str] | None = None) -> dict:
    index = LegalIndex.load(settings)
    evaluator = Evaluator(settings, index=index)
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
        target = out_dir if name == "questions" else out_dir / "final" / name
        reports[name] = evaluator.run(path, out_dir=target, k=k, progress=progress, warmup=warmup)
    return reports


def summarize(reports: dict[str, dict], k: int = 10, skipped: dict[str, str] | None = None) -> dict:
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
    return {
        "snapshot": {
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
        },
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
    }


def to_markdown(summary: dict, k: int = 10) -> str:
    snap = summary["snapshot"]
    lines = [
        "# Báo cáo đánh giá cuối (W1-C6)",
        "",
        "Sinh bởi `python scripts/run_final_eval.py`; mọi số đọc từ `data/eval/results.json` "
        "và `data/eval/final/<bộ>/results.json` của cùng lần chạy.",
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
        ("embedder", "Embedder của chỉ mục đã nạp"), ("dense", "Dense search"),
        ("mode", "Chế độ trả lời"), ("llm", "LLM"), ("warmup", "Warmup"),
    ):
        value = snap.get(key)
        if key == "index_manifest_hash" and value:
            value = value[:16]
        lines.append(f"| {label} | `{value}` |")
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
    lines += ["## Hạn chế", "",
              "- Chỉ 7 luật; bộ dev 25 câu có đáp án, vừa dùng chọn cấu hình vừa báo cáo (CI rộng).",
              "- Không có bộ test độc lập: bộ ngoài YuITC/BKAI chưa xác minh được quyền sử dụng nên không dùng (B5, #19).",
              "- Bộ OOD/robustness/ambiguous/demo do nhóm tự soạn; chưa có đánh giá thủ công quy mô lớn.",
              "- Thước đo trích dẫn và claim_support là heuristic; không đo được diễn giải sai về nghĩa.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", default=None, help="thư mục ghi kết quả (mặc định data/eval)")
    ap.add_argument("--llm", action="store_true", help="đo chế độ LLM theo LEGAL_RAG_LLM_PROVIDER")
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
    if not args.llm:
        settings.llm_provider = "extractive"
    eval_dir = settings.eval_dir
    out_dir = Path(args.out) if args.out else eval_dir
    skipped: dict[str, str] = {}
    reports = run(settings, eval_dir=eval_dir, out_dir=out_dir, warmup=args.warmup, k=args.k,
                  progress=not args.quiet, skipped=skipped)
    for name, why in skipped.items():
        print(f"• Bỏ qua {name}: {why}")
    summary = summarize(reports, k=args.k, skipped=skipped)
    (out_dir / "final_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "final_report.md").write_text(to_markdown(summary, k=args.k), encoding="utf-8")
    print(f"• Báo cáo: {out_dir / 'final_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
