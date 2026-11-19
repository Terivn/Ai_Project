"""Tuỳ chọn: fine-tune embedder đa ngữ trên truy vấn tổng hợp.

Dữ liệu đầu vào do ``python -m legal_rag synthetic`` sinh ra:

* ``data/synthetic/queries.jsonl`` — câu hỏi tổng hợp + ``chunk_id``;
* ``data/corpus/chunks.jsonl``      — văn bản chunk tương ứng.

Mỗi cặp (truy vấn, chunk) được dùng làm cặp dương trong
``MultipleNegativesRankingLoss`` (InfoNCE, in-batch negatives). Cách làm này
bám theo hướng tiếp cận của arXiv:2412.00657: tận dụng cấu trúc văn bản luật để
tạo dữ liệu huấn luyện khi không có tập gán nhãn lớn.

Script **không bắt buộc** cho hệ thống chạy offline. Chỉ dùng khi có GPU/CPU đủ
mạnh và muốn cải thiện truy hồi dense. Ví dụ::

    python scripts/finetune_embedder.py --epochs 2

    # Sau đó build lại chỉ mục với model mới
    set LEGAL_RAG_ST_MODEL=models/legal-embedder
    python -m legal_rag build-index

Lưu ý: cần đánh giá lại trên ``data/eval/questions.jsonl`` trước khi dùng model
mới, vì fine-tune trên truy vấn tổng hợp có thể làm giảm chất lượng thật.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from legal_rag.synthetic import build_training_pairs  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune sentence-transformers trên truy vấn tổng hợp."
    )
    parser.add_argument(
        "--queries",
        default=str(ROOT / "data" / "synthetic" / "queries.jsonl"),
        help="tệp truy vấn tổng hợp (mặc định data/synthetic/queries.jsonl)",
    )
    parser.add_argument(
        "--chunks",
        default=str(ROOT / "data" / "corpus" / "chunks.jsonl"),
        help="tệp chunk tương ứng",
    )
    parser.add_argument(
        "--base-model",
        default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        help="model gốc",
    )
    parser.add_argument(
        "--output",
        default=str(ROOT / "models" / "legal-embedder"),
        help="thư mục lưu model sau fine-tune",
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--max-pairs", type=int, default=0, help="0 = dùng toàn bộ")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    queries = Path(args.queries)
    chunks = Path(args.chunks)
    if not queries.exists() or not chunks.exists():
        print(
            "Thiếu dữ liệu huấn luyện.\n"
            "Chạy trước:\n"
            "  python -m legal_rag synthetic --per-chunk 3\n",
            file=sys.stderr,
        )
        return 2

    pairs = build_training_pairs(queries, chunks)
    if not pairs:
        print("Không ghép được cặp (truy vấn, chunk) nào.", file=sys.stderr)
        return 2
    if args.max_pairs:
        pairs = pairs[: args.max_pairs]

    try:
        from sentence_transformers import InputExample, SentenceTransformer, losses
        from torch.utils.data import DataLoader
    except ImportError as exc:  # pragma: no cover - phụ thuộc môi trường
        print(
            "Cần cài sentence-transformers và torch để fine-tune:\n"
            "  pip install sentence-transformers torch\n"
            f"Chi tiết: {exc}",
            file=sys.stderr,
        )
        return 2

    random.seed(args.seed)
    random.shuffle(pairs)
    examples = [
        InputExample(texts=[row["anchor"], row["positive"]]) for row in pairs
    ]
    loader = DataLoader(examples, shuffle=True, batch_size=args.batch_size)

    print(f"• Nạp model gốc: {args.base_model}")
    model = SentenceTransformer(args.base_model, device=args.device)
    loss = losses.MultipleNegativesRankingLoss(model)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    print(
        f"• Fine-tune {len(examples):,} cặp · {args.epochs} epoch · "
        f"batch {args.batch_size} · device {args.device}"
    )
    model.fit(
        train_objectives=[(loader, loss)],
        epochs=args.epochs,
        warmup_steps=args.warmup_steps,
        optimizer_params={"lr": args.learning_rate},
        output_path=str(out),
        show_progress_bar=True,
    )
    model.save(str(out))
    print(f"✓ Đã lưu model: {out}")
    print("  Dùng bằng: LEGAL_RAG_ST_MODEL=%s" % out)
    print("  rồi chạy lại: python -m legal_rag build-index && python -m legal_rag eval")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
