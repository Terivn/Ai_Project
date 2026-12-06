"""Giao diện dòng lệnh (CLI) của Legal-RAG.

Ví dụ::

    python -m legal_rag ingest data/raw/laws
    python -m legal_rag build-index
    python -m legal_rag ask "Lao động nữ được nghỉ thai sản bao lâu?"
    python -m legal_rag search "thời hạn góp vốn" --top-k 5
    python -m legal_rag serve --port 8000
    python -m legal_rag eval
    python -m legal_rag synthetic --per-chunk 3
    python -m legal_rag stats
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .config import default_settings

if hasattr(sys.stdout, "reconfigure"):
    try:  # console Windows mặc định cp1258 — buộc UTF-8 để in tiếng Việt.
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:  # pragma: no cover - console không hỗ trợ
        pass


# --------------------------------------------------------------------- tiện ích
def _dump(data) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def _settings_from_args(args: argparse.Namespace):
    overrides = {}
    for name in (
        "embedder",
        "reranker",
        "llm_provider",
        "llm_model",
        "fusion",
        "top_k_final",
        "min_confidence",
        "doc2query",
    ):
        value = getattr(args, name, None)
        if value is not None:
            overrides[name] = value
    return default_settings(**overrides)


def _load_index(settings, *, build_if_missing: bool = False):
    from .index import LegalIndex

    try:
        return LegalIndex.load(settings)
    except FileNotFoundError:
        if build_if_missing:
            print("• Chưa có chỉ mục, đang build từ corpus hiện có …")
            return LegalIndex.build(settings)
        raise SystemExit(
            "Chưa có hoặc không tìm thấy chỉ mục. Nếu sử dụng baseline kèm repository, "
            "khôi phục artifact từ Git theo README. Nếu cần tạo chỉ mục mới, chạy "
            "ingest/build-index với đường dẫn corpus và index riêng."
        )


# ------------------------------------------------------------------ lệnh ingest
def cmd_ingest(args: argparse.Namespace) -> int:
    from .ingest.pipeline import ingest

    settings = _settings_from_args(args)
    if args.paths:
        raw_paths = args.paths
    else:
        # data/raw có thể chứa cả PDF/HTML gốc và tệp đã chuẩn hoá; ưu tiên
        # documents.jsonl để tránh nạp trùng cùng một văn bản nhiều lần.
        canonical = settings.raw_dir / "documents.jsonl"
        raw_paths = [str(canonical if canonical.exists() else settings.raw_dir)]
    paths = [Path(p) for p in raw_paths]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        print(f"Không tìm thấy đường dẫn: {', '.join(missing)}", file=sys.stderr)
        return 2

    print(f"• Nạp {len(paths)} đường dẫn …")
    _, _, report = ingest(paths, settings, limit=args.limit)
    print(
        f"✓ {report.documents} văn bản, {report.chunks:,} chunk, "
        f"{report.parents:,} parent (bỏ qua {report.skipped})"
    )
    for row in report.per_document:
        print(
            f"  - {row['doc_id']:<32} {row['chunks']:>5} chunk  "
            f"{row['articles']:>4} điều  {row['title'][:48]}"
        )
    if args.json:
        _dump(report.__dict__)
    return 0


# ------------------------------------------------------------- lệnh build-index
def cmd_build_index(args: argparse.Namespace) -> int:
    from .index import LegalIndex
    from .index.embedder import get_embedder

    settings = _settings_from_args(args)
    doc2query = None
    if args.doc2query:
        from .synthetic import load_doc2query

        doc2query = load_doc2query(settings.doc2query_path)
        print(f"• Dùng {len(doc2query):,} chunk có truy vấn tổng hợp (doc2query).")

    embedder = get_embedder(settings)
    print(f"• Embedder: {embedder.name}")
    LegalIndex.build(settings, embedder=embedder, doc2query=doc2query)
    manifest = json.loads((settings.index_dir / "manifest.json").read_text(encoding="utf-8"))
    print("✓ Đã build chỉ mục:")
    _dump(manifest)
    return 0


# --------------------------------------------------------------------- lệnh ask
def cmd_ask(args: argparse.Namespace) -> int:
    from .generate.answerer import RAGAnswerer

    settings = _settings_from_args(args)
    index = _load_index(settings)
    answerer = RAGAnswerer(settings, index=index)
    answer = answerer.ask(
        args.question,
        top_k=args.top_k,
        doc_ids=args.doc or None,
        method=args.method,
    )
    if args.json:
        _dump(answer.to_dict())
        return 0

    print(answer.answer)
    if answer.citations:
        print("\nNguồn trích dẫn:")
        for c in answer.citations:
            print(f"  [{c.index}] {c.label()}")
            if c.source_url:
                print(f"      {c.source_url}")
    print(
        f"\nĐộ tin cậy: {answer.confidence:.2f} · "
        f"chế độ: {answer.mode} · {answer.latency_ms:.0f} ms"
    )
    for w in answer.warnings:
        print(f"  ! {w}")
    return 0


# ------------------------------------------------------------------ lệnh search
def cmd_search(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    index = _load_index(settings)
    result = index.search(
        args.query,
        top_k=args.top_k,
        doc_ids=args.doc or None,
        method=args.method,
    )
    if args.json:
        _dump(
            {
                "query": args.query,
                "trace": result.trace.to_dict(),
                "results": [c.to_dict() for c in result.chunks],
            }
        )
        return 0

    print(f"Truy vấn: {args.query}")
    print(
        f"  BM25={result.trace.candidates_bm25} · dense={result.trace.candidates_dense} · "
        f"rerank={result.trace.reranked} · {result.trace.took_ms:.1f} ms"
    )
    for i, c in enumerate(result.chunks, start=1):
        ch = c.chunk
        print(f"\n[{i}] {c.score:.3f}  Điều {ch.article_no}. {ch.article_title}")
        print(f"    {ch.doc_title}")
        body = (ch.raw_text or ch.text).replace("\n", " ")
        print(f"    {body[:300]}{'…' if len(body) > 300 else ''}")
    return 0


# ------------------------------------------------------------------- lệnh serve
def cmd_serve(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    try:
        import uvicorn
    except ImportError:
        print("Cần cài uvicorn/fastapi: pip install fastapi uvicorn", file=sys.stderr)
        return 2

    from .api.app import create_app

    app = create_app(settings)
    print(f"• Giao diện: http://{args.host}:{args.port}/")
    print(f"• Tài liệu API: http://{args.host}:{args.port}/docs")
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level.lower())
    return 0


# -------------------------------------------------------------------- lệnh eval
def cmd_eval(args: argparse.Namespace) -> int:
    from .eval import Evaluator

    settings = _settings_from_args(args)
    offline_aliases = {"extractive", "offline", "none", ""}
    provider = (settings.llm_provider or "").lower()
    if getattr(args, "llm", False):
        if provider in offline_aliases:
            print(
                "--llm cần LEGAL_RAG_LLM_PROVIDER khác 'extractive' (ví dụ openai/ollama).",
                file=sys.stderr,
            )
            return 2
    else:
        # Eval mặc định extractive: không để .env bật LLM ngầm (sự cố 30/30 câu
        # 401 → fallback). Muốn đo LLM phải truyền --llm rõ ràng.
        if provider not in offline_aliases:
            print(
                f"• Bỏ qua LEGAL_RAG_LLM_PROVIDER={settings.llm_provider}: eval mặc định "
                "chạy extractive. Thêm --llm để đo chế độ LLM.",
                file=sys.stderr,
            )
        settings.llm_provider = "extractive"
    official_questions = settings.eval_dir / "questions.jsonl"
    questions = Path(args.questions) if args.questions else official_questions
    if not questions.exists():
        print(f"Không tìm thấy bộ câu hỏi: {questions}", file=sys.stderr)
        return 2
    # data/eval/results.json|md là nguồn số chính thức (README trỏ tới). Chỉ lệnh
    # chuẩn mới được ghi vào đó khi không có --out; run khác chuẩn (LLM, bộ câu
    # khác, k khác, embedder/reranker khác) phải ghi ra chỗ khác (#33 R-04).
    # Kiểm tra cả cấu hình hiệu lực từ biến môi trường LEGAL_RAG_* (#33 R-04a).
    from .eval.protocol import env_deviations

    deviations = []
    if questions.resolve() != official_questions.resolve():
        deviations.append(f"--questions {questions}")
    if getattr(args, "llm", False):
        deviations.append("--llm")
    if args.k != 10:
        deviations.append(f"--k {args.k}")
    for name in ("embedder", "reranker"):
        if getattr(args, name, None) is not None:
            deviations.append(f"--{name} {getattr(args, name)}")
    deviations += env_deviations(settings)
    if deviations and not getattr(args, "out", None):
        print(
            "Lần chạy này khác lệnh eval chuẩn ("
            + ", ".join(deviations)
            + ") nên không ghi đè báo cáo chính thức "
            f"{settings.eval_dir / 'results.json'}.\n"
            "Thêm --out <thư mục> để ghi ra chỗ khác (truyền --out "
            f"{settings.eval_dir} nếu thật sự muốn thay báo cáo chính thức).",
            file=sys.stderr,
        )
        return 2
    index = _load_index(settings)
    out_dir = Path(args.out) if getattr(args, "out", None) else settings.eval_dir
    report = Evaluator(settings, index=index).run(
        questions, k=args.k, out_dir=out_dir, warmup=args.warmup
    )
    print()
    _dump(
        {
            "n_questions": report["n_questions"],
            "retrieval": report["retrieval"],
            "citations": report["citations"],
            "answers": report["answers"],
            "refusal": report["refusal"],
            "latency_ms": report["latency_ms"],
            "generation": report.get("generation", {}),
            "settings": {"mode": report["settings"].get("mode"), "warmup": report.get("warmup")},
        }
    )
    print(f"\nBáo cáo: {out_dir / 'results.md'}")
    return 0


# --------------------------------------------------------------- lệnh synthetic
def cmd_synthetic(args: argparse.Namespace) -> int:
    from .synthetic import generate_dataset, write_dataset

    settings = _settings_from_args(args)
    rows = generate_dataset(
        settings.chunks_path,
        per_chunk=args.per_chunk,
        include_short=not args.no_short,
    )
    out = Path(args.out) if args.out else settings.data_dir / "synthetic" / "queries.jsonl"
    write_dataset(rows, out, doc2query_path=settings.doc2query_path if args.write_doc2query else None)
    print(f"✓ {len(rows):,} truy vấn tổng hợp cho {len({r['chunk_id'] for r in rows}):,} chunk")
    print(f"  {out}")
    if args.write_doc2query:
        print(f"  doc2query: {settings.doc2query_path}")
    return 0


# ------------------------------------------------------------------- lệnh stats
def cmd_stats(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    index = _load_index(settings)
    stats = index.stats()
    if args.json:
        _dump(stats)
        return 0
    print(
        f"Văn bản: {stats['documents']} · chunk: {stats['chunks']:,} · "
        f"parent: {stats['parents']:,} · vocab BM25: {stats['bm25_vocab']:,}"
    )
    print(f"Embedder: {stats['embedder']} (dense={stats['dense']}, dim={stats['dim']})")
    print()
    for doc in stats["docs"]:
        print(
            f"  {doc['doc_id']:<32} {doc['chunks']:>5} chunk  "
            f"{doc['doc_number']:<14} {doc['title']}"
        )
    return 0


# ---------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m legal_rag",
        description="Hỏi đáp văn bản pháp luật Việt Nam bằng RAG (offline-first).",
    )
    parser.add_argument("--version", action="version", version=f"legal-rag {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--embedder", choices=["auto", "st", "hashing", "openai"], default=None)
        p.add_argument(
            "--reranker", choices=["none", "heuristic", "late", "cross"], default=None
        )
        p.add_argument("--json", action="store_true", help="in kết quả dạng JSON")

    p_ing = sub.add_parser("ingest", help="nạp văn bản thô và tạo chunk")
    p_ing.add_argument(
        "paths",
        nargs="*",
        help="tệp/thư mục văn bản (mặc định data/raw/documents.jsonl nếu có)",
    )
    p_ing.add_argument("--limit", type=int, default=None, help="chỉ nạp N văn bản đầu")
    add_common(p_ing)
    p_ing.set_defaults(func=cmd_ingest)

    p_build = sub.add_parser("build-index", help="xây chỉ mục BM25 + dense")
    p_build.add_argument(
        "--doc2query",
        action="store_true",
        help="dùng truy vấn tổng hợp (data/corpus/doc2query.jsonl) khi build",
    )
    add_common(p_build)
    p_build.set_defaults(func=cmd_build_index)

    p_ask = sub.add_parser("ask", help="hỏi đáp kèm trích dẫn")
    p_ask.add_argument("question")
    p_ask.add_argument("--top-k", type=int, default=None)
    p_ask.add_argument("--doc", action="append", help="giới hạn theo doc_id (lặp lại được)")
    p_ask.add_argument("--method", choices=["hybrid", "bm25", "dense"], default="hybrid")
    add_common(p_ask)
    p_ask.set_defaults(func=cmd_ask)

    p_search = sub.add_parser("search", help="tìm kiếm đoạn văn liên quan")
    p_search.add_argument("query")
    p_search.add_argument("--top-k", type=int, default=5)
    p_search.add_argument("--doc", action="append")
    p_search.add_argument("--method", choices=["hybrid", "bm25", "dense"], default="hybrid")
    add_common(p_search)
    p_search.set_defaults(func=cmd_search)

    p_serve = sub.add_parser("serve", help="chạy API + giao diện web")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--log-level", default="info")
    add_common(p_serve)
    p_serve.set_defaults(func=cmd_serve)

    p_eval = sub.add_parser("eval", help="chạy đánh giá trên bộ câu hỏi vàng")
    p_eval.add_argument("--questions", default=None)
    p_eval.add_argument("--k", type=int, default=10)
    p_eval.add_argument(
        "--warmup", type=int, default=3,
        help="số câu chạy trước để nạp model/cache, không tính điểm (mặc định 3)",
    )
    p_eval.add_argument("--out", default=None, help="thư mục ghi results.json/results.md")
    llm_group = p_eval.add_mutually_exclusive_group()
    llm_group.add_argument(
        "--llm", dest="llm", action="store_true",
        help="đo chế độ LLM theo LEGAL_RAG_LLM_PROVIDER (mặc định: extractive)",
    )
    llm_group.add_argument(
        "--no-llm", dest="llm", action="store_false", help="ép chế độ extractive (mặc định)"
    )
    p_eval.set_defaults(llm=False)
    add_common(p_eval)
    p_eval.set_defaults(func=cmd_eval)

    p_syn = sub.add_parser("synthetic", help="sinh truy vấn tổng hợp từ corpus")
    p_syn.add_argument("--per-chunk", type=int, default=3)
    p_syn.add_argument("--out", default=None)
    p_syn.add_argument(
        "--write-doc2query",
        action="store_true",
        help="ghi thêm data/corpus/doc2query.jsonl để dùng cho build-index",
    )
    p_syn.add_argument("--no-short", action="store_true", help="bỏ truy vấn từ khoá ngắn")
    add_common(p_syn)
    p_syn.set_defaults(func=cmd_synthetic)

    p_stats = sub.add_parser("stats", help="thống kê chỉ mục và văn bản")
    add_common(p_stats)
    p_stats.set_defaults(func=cmd_stats)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args) or 0
    except KeyboardInterrupt:
        print("\nĐã hủy.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
