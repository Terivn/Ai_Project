#!/usr/bin/env python3
"""Đo retrieval chunks read-only, tách character audit khỏi exact token audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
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
MODEL_PREFIX = "st-"
REQUIRED_TOKENIZER_ARTIFACTS = ("tokenizer.json", "sentence_bert_config.json")


class AuditError(RuntimeError):
    """An audit precondition prevents a truthful result."""


@dataclass(frozen=True)
class TokenCounter:
    tokenizer: Any
    model_identity: str
    snapshot_revision: str
    tokenizer_sha256: str
    config_sha256: str
    runtime_limit: int
    library_versions: dict[str, str]

    def count(self, texts: Sequence[str]) -> list[int]:
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        return [
            len(encoding.ids)
            for encoding in self.tokenizer.encode_batch(list(texts), add_special_tokens=True)
        ]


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
                if not row["chunk_id"].endswith("::full"):
                    rows.append(row)
    except OSError as error:
        raise AuditError(f"Không thể đọc chunks input {path}: {error}") from error
    if not rows:
        raise AuditError(f"Không có retrieval chunk sau khi loại parent chunks trong {path}")
    return rows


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


def print_character_report(rows: Sequence[dict[str, Any]], chunks_path: Path, project_root: Path) -> None:
    lengths = [len(row["text"]) for row in rows]
    max_chars, mean_chars = describe_counts(lengths)
    ids = [row["chunk_id"] for row in rows]
    texts = [row["text"] for row in rows]
    print("Chunk audit (read-only)")
    print(f"input_path: {chunks_path}")
    print(f"input_sha256: {sha256(chunks_path)}")
    print(f"project_git_revision: {git_revision(project_root)}")
    print(f"audit_timestamp_utc: {datetime.now(timezone.utc).isoformat(timespec='seconds')}")
    print(f"python: {platform.python_version()}")
    print(f"total_chunks: {len(rows)}")
    print(f"max_characters: {max_chars}")
    print(f"mean_characters: {mean_chars:.2f}")
    print(f"chunks_over_900_characters: {sum(length > 900 for length in lengths)}")
    print(f"duplicate_exact_text: {len(texts) - len(set(texts))}")
    print(f"duplicate_chunk_id: {len(ids) - len(set(ids))}")


def _model_identity(value: object, source: str) -> str:
    if not isinstance(value, str) or not value.startswith(MODEL_PREFIX):
        raise AuditError(f"{source} không chứa SentenceTransformer identity hợp lệ: {value!r}")
    return value.removeprefix(MODEL_PREFIX)


def resolve_model_identity(manifest: dict[str, Any], embeddings_meta: dict[str, Any]) -> str:
    manifest_model = _model_identity(manifest.get("embedder"), "manifest.embedder")
    signature_model = _model_identity(embeddings_meta.get("signature"), "embeddings_meta.signature")
    if manifest_model != signature_model:
        raise AuditError(
            "Metadata model mâu thuẫn: "
            f"manifest={manifest_model!r}, embeddings_meta={signature_model!r}"
        )
    return manifest_model


def cache_root() -> Path:
    default = Path.home() / ".cache" / "huggingface" / "hub"
    return Path(os.environ.get("HF_HUB_CACHE", default))


def locate_snapshot(model_identity: str, revision: str | None = None) -> tuple[Path, str]:
    repository = cache_root() / f"models--{model_identity.replace('/', '--')}"
    snapshots = repository / "snapshots"
    if not snapshots.is_dir():
        raise AuditError(
            f"Không có cache snapshot cho {model_identity}. Cần tải đúng các artifact: "
            + ", ".join(REQUIRED_TOKENIZER_ARTIFACTS)
        )
    if revision is not None:
        candidate = snapshots / revision
        if not candidate.is_dir():
            raise AuditError(f"Không có snapshot revision {revision!r} cho {model_identity}")
        candidates = [candidate]
    else:
        candidates = sorted(path for path in snapshots.iterdir() if path.is_dir())
    complete = [
        path for path in candidates if all((path / artifact).is_file() for artifact in REQUIRED_TOKENIZER_ARTIFACTS)
    ]
    if len(complete) != 1:
        raise AuditError(
            f"Cần đúng một snapshot tokenizer hoàn chỉnh cho {model_identity}; "
            f"tìm thấy {len(complete)}. Artifacts bắt buộc: {', '.join(REQUIRED_TOKENIZER_ARTIFACTS)}"
        )
    return complete[0], complete[0].name


def load_token_counter(model_identity: str, revision: str | None = None) -> TokenCounter:
    try:
        import huggingface_hub
        import tokenizers
        from tokenizers import Tokenizer
    except ImportError as error:
        raise AuditError(f"Thiếu tokenizer-only dependency: {error.name}") from error
    snapshot, selected_revision = locate_snapshot(model_identity, revision)
    tokenizer_path = snapshot / "tokenizer.json"
    config_path = snapshot / "sentence_bert_config.json"
    try:
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        config = read_json(config_path)
        runtime_limit = config.get("max_seq_length")
        if not isinstance(runtime_limit, int) or runtime_limit <= 0:
            raise AuditError(f"sentence_bert_config.json thiếu max_seq_length hợp lệ: {config_path}")
    except Exception as error:
        raise AuditError(
            f"Không thể nạp tokenizer/config từ snapshot {selected_revision}: {error}"
        ) from error
    return TokenCounter(
        tokenizer=tokenizer,
        model_identity=model_identity,
        snapshot_revision=selected_revision,
        tokenizer_sha256=sha256(tokenizer_path),
        config_sha256=sha256(config_path),
        runtime_limit=runtime_limit,
        library_versions={"tokenizers": tokenizers.__version__, "huggingface_hub": huggingface_hub.__version__},
    )


def print_token_report(
    *, manifest: dict[str, Any], counter: TokenCounter, token_lengths: Sequence[int]
) -> None:
    max_tokens, mean_tokens = describe_counts(token_lengths)
    total_tokens = sum(token_lengths)
    truncated_tokens = sum(max(0, count - counter.runtime_limit) for count in token_lengths)
    truncated_percent = 100 * truncated_tokens / total_tokens if total_tokens else 0.0
    print("token_audit_status: COMPLETE")
    print(f"model_identity: {counter.model_identity}")
    print(f"tokenizer_snapshot_revision: {counter.snapshot_revision}")
    print(f"tokenizer_json_sha256: {counter.tokenizer_sha256}")
    print(f"sentence_bert_config_sha256: {counter.config_sha256}")
    print("tokenizer_versions: " + ", ".join(f"{key}={value}" for key, value in counter.library_versions.items()))
    print("counting_mode: tokenizer.json encode_batch + special-token post-processing; truncation=False; padding=False")
    print("model_prefix: none for this MiniLM passage model")
    print("baseline_build_tokenizer_revision: unavailable in index metadata; snapshot equivalence is unproven")
    print(f"runtime_sequence_limit: {counter.runtime_limit}")
    subject = manifest.get("audit_subject", "index")
    token_budget = manifest.get("chunk_token_budget", BASELINE_TOKEN_LIMIT)
    print(f"audit_subject: {subject}")
    print(f"chunk_token_budget: {token_budget}")
    print(f"baseline_token_limit: {BASELINE_TOKEN_LIMIT}")
    print(f"doc2query: {bool(manifest.get('doc2query', False))}")
    if manifest.get("doc2query", False):
        print("WARNING: doc2query=true; chunk.text excludes embedding augmentation.")
    print(f"max_tokens: {max_tokens}")
    print(f"mean_tokens: {mean_tokens:.2f}")
    print(f"chunks_over_128_tokens: {sum(count > BASELINE_TOKEN_LIMIT for count in token_lengths)}")
    print(f"chunks_over_configured_budget: {sum(count > token_budget for count in token_lengths)}")
    print(f"chunks_over_runtime_limit: {sum(count > counter.runtime_limit for count in token_lengths)}")
    print(f"total_tokens_before_truncation: {total_tokens}")
    print(f"total_tokens_truncated_at_runtime_limit: {truncated_tokens}")
    print("truncation_denominator: total_tokens_before_truncation")
    print(f"truncated_token_rate_percent: {truncated_percent:.2f}")
    print(f"retained_token_rate_percent: {100 - truncated_percent:.2f}")


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Read-only audit of indexed retrieval chunks.")
    parser.add_argument("--chunks-path", type=Path, default=DEFAULT_CHUNKS_PATH)
    parser.add_argument(
        "--tokenizer-revision",
        help="Pinned Hugging Face snapshot revision; default requires exactly one complete local snapshot.",
    )
    parser.add_argument(
        "--corpus-audit",
        action="store_true",
        help="Audit a candidate corpus before a dense index/metadata exists; requires --model-id.",
    )
    parser.add_argument("--model-id", help="Explicit model identity for --corpus-audit.")
    parser.add_argument("--token-budget", type=int, default=120)
    return parser.parse_args(argv)


def configure_output() -> None:
    """Keep Vietnamese audit evidence printable when Windows inherits a legacy code page."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="backslashreplace")


def main(argv: Iterable[str] | None = None) -> int:
    configure_output()
    args = parse_args(argv)
    chunks_path = args.chunks_path.resolve()
    project_root = Path(__file__).resolve().parents[1]
    try:
        rows = read_retrieval_chunks(chunks_path)
        print_character_report(rows, chunks_path, project_root)
    except AuditError as error:
        print(f"BLOCKED: {error}", file=sys.stderr)
        return 2
    try:
        if args.corpus_audit:
            if not args.model_id:
                raise AuditError("--corpus-audit yêu cầu --model-id; không suy đoán model từ corpus.")
            if args.token_budget <= 0:
                raise AuditError("--token-budget phải lớn hơn 0")
            manifest = {
                "audit_subject": "corpus",
                "doc2query": False,
                "chunk_token_budget": args.token_budget,
            }
            counter = load_token_counter(args.model_id, args.tokenizer_revision)
        else:
            manifest = read_json(chunks_path.parent / "manifest.json")
            embeddings_meta = read_json(chunks_path.parent / "embeddings_meta.json")
            counter = load_token_counter(
                resolve_model_identity(manifest, embeddings_meta), args.tokenizer_revision
            )
        token_lengths = counter.count([row["text"] for row in rows])
        if len(token_lengths) != len(rows):
            raise AuditError("Tokenizer trả về số lượng token count không khớp input")
        print_token_report(manifest=manifest, counter=counter, token_lengths=token_lengths)
    except AuditError as error:
        print("token_audit_status: BLOCKED")
        print(f"token_audit_reason: {error}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
