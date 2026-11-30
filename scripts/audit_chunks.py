#!/usr/bin/env python3
"""Đo baseline retrieval chunks mà không xây lại index hoặc gọi embedder."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from typing import Any


DEFAULT_CHUNKS_PATH = Path("data/index/chunks.jsonl")
BASELINE_TOKEN_LIMIT = 128


class AuditError(RuntimeError):
    """Raised when an audit precondition prevents a truthful result."""


@dataclass(frozen=True)
class TokenCounter:
    tokenizer: Any
    model_identity: str
    tokenizer_identity: str
    runtime_limit: int
    library_versions: dict[str, str]

    def count(self, texts: Sequence[str]) -> list[int]:
        encoded = self.tokenizer(
            list(texts),
            add_special_tokens=True,
            truncation=False,
            padding=False,
            return_length=True,
        )
        lengths = encoded["length"]
        return [int(length) for length in lengths]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise AuditError(f"Không thể đọc JSON metadata {path}: {error}") from error
    if not isinstance(value, dict):
        raise AuditError(f"JSON metadata {path} phải là object")
    return value


def read_retrieval_chunks(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise AuditError(f"Không tìm thấy chunks input: {path}")
    rows: list[dict[str, Any]] = []
    try:
        with path.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    raise AuditError(f"JSONL không hợp lệ: dòng trống tại {path}:{line_number}")
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as error:
                    raise AuditError(
                        f"JSONL không hợp lệ tại {path}:{line_number}: {error.msg}"
                    ) from error
                if not isinstance(row, dict):
                    raise AuditError(f"JSONL {path}:{line_number} phải là object")
                for field_name in ("chunk_id", "text"):
                    if not isinstance(row.get(field_name), str):
                        raise AuditError(
                            f"JSONL {path}:{line_number} thiếu trường string {field_name!r}"
                        )
                # Parent records live in parents.jsonl. Keep this guard for supplied combined files.
                if not row["chunk_id"].endswith("::full"):
                    rows.append(row)
    except OSError as error:
        raise AuditError(f"Không thể đọc chunks input {path}: {error}") from error
    if not rows:
        raise AuditError(f"Không có retrieval chunk sau khi loại parent chunks trong {path}")
    return rows


def model_name_from_metadata(manifest: dict[str, Any], embeddings_meta: dict[str, Any]) -> str:
    for value in (manifest.get("embedder"), embeddings_meta.get("signature")):
        if isinstance(value, str) and value.startswith("st-"):
            return value.removeprefix("st-")
    raise AuditError(
        "Không xác định được SentenceTransformer baseline từ manifest/embeddings metadata; "
        "audit không được thay thế bằng tokenizer hashing."
    )


def load_token_counter(model_identity: str) -> TokenCounter:
    try:
        import sentence_transformers
        import tokenizers
        import transformers
        from sentence_transformers import SentenceTransformer
    except (ImportError, OSError) as error:
        raise AuditError(f"Không thể tải thư viện tokenizer/model runtime: {error}") from error
    try:
        model = SentenceTransformer(model_identity, device="cpu", local_files_only=True)
    except Exception as error:
        raise AuditError(
            "Tokenizer/model baseline không có trong local cache; audit không tải model qua mạng. "
            f"Model yêu cầu: {model_identity}. Chi tiết: {error}"
        ) from error
    runtime_limit = int(getattr(model, "max_seq_length", 0))
    if runtime_limit <= 0:
        raise AuditError(f"Không xác định được effective sequence limit của {model_identity}")
    tokenizer = model.tokenizer
    return TokenCounter(
        tokenizer=tokenizer,
        model_identity=model_identity,
        tokenizer_identity=str(getattr(tokenizer, "name_or_path", model_identity)),
        runtime_limit=runtime_limit,
        library_versions={
            "sentence-transformers": sentence_transformers.__version__,
            "transformers": transformers.__version__,
            "tokenizers": tokenizers.__version__,
        },
    )


def git_revision(project_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(project_root), "rev-parse", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise AuditError(f"Không xác định được Git revision: {error}") from error


def describe_counts(values: Sequence[int]) -> tuple[int, float]:
    if not values:
        raise AuditError("Không thể tính thống kê trên tập rỗng")
    return max(values), fmean(values)


def print_report(
    *,
    chunks_path: Path,
    manifest: dict[str, Any],
    counter: TokenCounter,
    rows: Sequence[dict[str, Any]],
    token_lengths: Sequence[int],
    project_root: Path,
) -> None:
    char_lengths = [len(row["text"]) for row in rows]
    max_chars, mean_chars = describe_counts(char_lengths)
    max_tokens, mean_tokens = describe_counts(token_lengths)
    total_tokens = sum(token_lengths)
    truncated_tokens = sum(max(0, count - counter.runtime_limit) for count in token_lengths)
    truncated_percent = 100 * truncated_tokens / total_tokens if total_tokens else 0.0
    retained_percent = 100 - truncated_percent
    ids = [row["chunk_id"] for row in rows]
    texts = [row["text"] for row in rows]
    is_doc2query = bool(manifest.get("doc2query", False))

    print("Chunk audit (read-only)")
    print(f"input_path: {chunks_path}")
    print(f"input_sha256: {sha256(chunks_path)}")
    print(f"project_git_revision: {git_revision(project_root)}")
    print(f"audit_timestamp_utc: {datetime.now(timezone.utc).isoformat(timespec='seconds')}")
    print(f"python: {platform.python_version()}")
    print(f"model_identity: {counter.model_identity}")
    print(f"tokenizer_identity: {counter.tokenizer_identity}")
    print("tokenizer_versions: " + ", ".join(f"{k}={v}" for k, v in counter.library_versions.items()))
    print("counting_mode: exact tokenizer; text field + special tokens; truncation=False; padding=False")
    print("model_prefix: none for MiniLM passage encoding")
    print(f"runtime_sequence_limit: {counter.runtime_limit}")
    print(f"baseline_token_limit: {BASELINE_TOKEN_LIMIT}")
    print(f"doc2query: {is_doc2query}")
    if is_doc2query:
        print("WARNING: doc2query=true; chunk.text token counts exclude embedding augmentation.")
    print(f"total_chunks: {len(rows)}")
    print(f"max_characters: {max_chars}")
    print(f"mean_characters: {mean_chars:.2f}")
    print(f"chunks_over_900_characters: {sum(length > 900 for length in char_lengths)}")
    print(f"max_tokens: {max_tokens}")
    print(f"mean_tokens: {mean_tokens:.2f}")
    print(f"chunks_over_128_tokens: {sum(count > BASELINE_TOKEN_LIMIT for count in token_lengths)}")
    print(
        "chunks_over_runtime_limit: "
        f"{sum(count > counter.runtime_limit for count in token_lengths)}"
    )
    print(f"total_tokens_before_truncation: {total_tokens}")
    print(f"total_tokens_truncated_at_runtime_limit: {truncated_tokens}")
    print("truncation_denominator: total_tokens_before_truncation")
    print(f"truncated_token_rate_percent: {truncated_percent:.2f}")
    print(f"retained_token_rate_percent: {retained_percent:.2f}")
    print(f"duplicate_exact_text: {len(texts) - len(set(texts))}")
    print(f"duplicate_chunk_id: {len(ids) - len(set(ids))}")


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Read-only audit of indexed retrieval chunks.")
    parser.add_argument(
        "--chunks-path",
        type=Path,
        default=DEFAULT_CHUNKS_PATH,
        help="JSONL retrieval chunk input (default: data/index/chunks.jsonl)",
    )
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    chunks_path = args.chunks_path.resolve()
    index_dir = chunks_path.parent
    try:
        rows = read_retrieval_chunks(chunks_path)
        manifest = read_json(index_dir / "manifest.json")
        embeddings_meta = read_json(index_dir / "embeddings_meta.json")
        counter = load_token_counter(model_name_from_metadata(manifest, embeddings_meta))
        token_lengths = counter.count([row["text"] for row in rows])
        if len(token_lengths) != len(rows):
            raise AuditError("Tokenizer trả về số lượng token count không khớp input")
        print_report(
            chunks_path=chunks_path,
            manifest=manifest,
            counter=counter,
            rows=rows,
            token_lengths=token_lengths,
            project_root=Path(__file__).resolve().parents[1],
        )
    except AuditError as error:
        print(f"BLOCKED: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
