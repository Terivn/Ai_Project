"""Kiểm tra 3 bộ câu hỏi khó của W1-C3 (#3).

    python scripts/verify_eval_sets.py

Kiểm tra: schema chung, số câu tối thiểu, Điều vàng + ``answer_contains`` của
``robustness`` có thật trong corpus, cụm ``check_absent`` của ``ood_hard`` không có
trong corpus, và không câu nào trùng/gần trùng ``questions.jsonl`` (dev) hay
``demo_questions.jsonl``. Thoát mã 1 nếu có lỗi.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from legal_rag.eval.datasets import (  # noqa: E402
    article_texts,
    check_absent,
    load_jsonl,
    near_duplicates,
    validate_schema,
    verify_gold,
)

SETS = {
    # tên file: (answerable, expected_behavior, số câu tối thiểu)
    "ood_hard.jsonl": (False, "refuse", 25),
    "robustness.jsonl": (True, "answer", 15),
    "ambiguous.jsonl": (False, "clarify", 8),
}
OOD_GROUPS = ("ngoai-corpus", "het-hieu-luc", "thieu-du-kien")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval-dir", default=str(ROOT / "data" / "eval"))
    ap.add_argument("--chunks", default=str(ROOT / "data" / "corpus" / "chunks.jsonl"))
    ap.add_argument("--threshold", type=float, default=0.6)
    args = ap.parse_args(argv)

    eval_dir = Path(args.eval_dir)
    articles = article_texts(args.chunks)
    corpus = "\n".join(articles.values())
    reference = load_jsonl(eval_dir / "questions.jsonl")
    demo = eval_dir / "demo_questions.jsonl"
    if demo.exists():
        reference += load_jsonl(demo)

    errors: list[str] = []
    all_rows: list[dict] = []
    for name, (answerable, behavior, minimum) in SETS.items():
        rows = load_jsonl(eval_dir / name)
        all_rows += rows
        errs = validate_schema(rows, answerable=answerable, behavior=behavior)
        if len(rows) < minimum:
            errs.append(f"{name}: chỉ có {len(rows)} câu, cần >= {minimum}")
        errs += verify_gold(rows, articles)
        errs += check_absent(rows, corpus)
        for rid, ref, sim in near_duplicates(rows, reference, threshold=args.threshold):
            errs.append(f"{rid}: trùng/gần trùng câu {ref} (độ giống {sim})")
        cats = Counter(r.get("category") for r in rows)
        print(f"{name}: {len(rows)} câu · " + ", ".join(f"{c}={n}" for c, n in sorted(cats.items())))
        if name == "ood_hard.jsonl":
            for g in OOD_GROUPS:
                if cats.get(g, 0) < 5:
                    errs.append(f"{name}: nhóm '{g}' chỉ có {cats.get(g, 0)} câu, cần >= 5")
        errors += [f"[{name}] {e}" for e in errs]

    ids = Counter(str(r.get("id")) for r in all_rows)
    errors += [f"id '{i}' trùng giữa các bộ" for i, n in ids.items() if n > 1]
    for rid, ref, sim in near_duplicates(all_rows, all_rows, threshold=0.95):
        if rid != ref:
            errors.append(f"{rid} gần trùng {ref} trong cùng bộ C3 (độ giống {sim})")

    if errors:
        print("\nLỖI:")
        for e in errors:
            print(" -", e)
        return 1
    print("\nOK: schema hợp lệ, Điều vàng và snippet có thật, không trùng dev/demo.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
