#!/usr/bin/env python3
"""Read-only integrity check for a frozen or newly built Legal-RAG index."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from legal_rag.index.embedder import content_hash  # noqa: E402

REQUIRED_PROVENANCE = (
    "text_hash", "corpus_sha256", "config_snapshot", "git_commit",
    "build_time", "n_chunks", "n_parents", "token_stats", "embedder_signature",
)
REQUIRED_CONFIG_SNAPSHOT = (
    "requested_embedder", "embedder_signature", "st_model",
    "chunk_tokenizer_revision", "chunk_token_budget", "embed_batch_size",
    "embed_device", "hashing_dim", "openai_embedding_model", "doc2query",
    "document_prefix", "runtime_token_limit",
)
REQUIRED_TOKEN_STATS = ("method", "min", "max", "mean")


def validate_provenance_metadata(manifest: dict, errors: list[str]) -> None:
    revision = manifest.get("git_commit")
    if not isinstance(revision, str) or re.fullmatch(r"[0-9a-fA-F]{40}", revision) is None:
        errors.append("git_commit must be a full 40-character hexadecimal SHA-1")

    build_time = manifest.get("build_time")
    if not isinstance(build_time, str):
        errors.append("build_time must be a timezone-aware ISO 8601 timestamp")
    else:
        try:
            timestamp = datetime.fromisoformat(build_time)
            if timestamp.tzinfo is None or timestamp.utcoffset() is None:
                raise ValueError("timezone missing")
        except ValueError:
            errors.append("build_time must be a timezone-aware ISO 8601 timestamp")

    snapshot = manifest.get("config_snapshot")
    if not isinstance(snapshot, dict):
        errors.append("config_snapshot must be an object")
    else:
        missing = [key for key in REQUIRED_CONFIG_SNAPSHOT if key not in snapshot]
        if missing:
            errors.append("config_snapshot missing required fields: " + ", ".join(missing))
        for key in ("embedder_signature", "doc2query", "document_prefix",
                    "runtime_token_limit", "chunk_token_budget"):
            if key in snapshot and snapshot[key] != manifest.get(key):
                errors.append(f"config_snapshot {key} mismatch")

    stats = manifest.get("token_stats")
    if not isinstance(stats, dict):
        errors.append("token_stats must be an object")
        return
    missing_stats = [key for key in REQUIRED_TOKEN_STATS if key not in stats]
    if missing_stats:
        errors.append("token_stats missing required fields: " + ", ".join(missing_stats))
        return
    method = stats["method"]
    if method == "not_measured":
        if any(stats[key] is not None for key in ("min", "max", "mean")):
            errors.append("token_stats not_measured values must be null")
    elif method == "exact_tokenizer":
        minimum, maximum, mean = stats["min"], stats["max"], stats["mean"]
        finite_mean = type(mean) is int or (type(mean) is float and math.isfinite(mean))
        if (type(minimum) is not int or type(maximum) is not int
                or minimum <= 0 or maximum <= 0):
            errors.append("token_stats exact min/max must be positive integers")
        if not finite_mean:
            errors.append("token_stats exact mean must be finite")
        if (type(minimum) is int and type(maximum) is int
                and finite_mean and not minimum <= mean <= maximum):
            errors.append("token_stats exact min <= mean <= max required")
        for key in ("chunk_token_budget", "runtime_token_limit"):
            limit = manifest.get(key)
            if type(limit) is not int or limit <= 0:
                errors.append(f"token_stats exact {key} must be a positive integer")
            elif type(maximum) is int and maximum > limit:
                errors.append(f"token_stats max exceeds {key}")
    else:
        errors.append("token_stats method must be exact_tokenizer or not_measured")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            raise ValueError(f"{path}:{number}: empty JSONL line")
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{number}: expected object")
        rows.append(row)
    return rows


def verify(corpus_dir: Path, index_dir: Path, *, strict: bool = False) -> tuple[list[str], bool]:
    """Return integrity errors and whether provenance is legacy/unverified."""
    errors: list[str] = []
    chunks = read_jsonl(index_dir / "chunks.jsonl")
    corpus_path = corpus_dir / "chunks.jsonl"
    manifest = read_json(index_dir / "manifest.json")
    meta = read_json(index_dir / "embeddings_meta.json")
    ids = read_json(index_dir / "chunk_ids.json")
    parents = read_jsonl(index_dir / "parents.jsonl")
    documents = read_jsonl(corpus_dir / "documents.jsonl")
    vectors = np.load(index_dir / "embeddings.npy", allow_pickle=False)

    if not isinstance(manifest, dict) or not isinstance(meta, dict):
        return ["manifest and embeddings metadata must be objects"], False

    chunk_ids = [row.get("chunk_id") for row in chunks]
    if not chunks or any(not isinstance(row.get("chunk_id"), str) or not row["chunk_id"].strip()
                         or not isinstance(row.get("text"), str) or not row["text"].strip()
                         for row in chunks):
        errors.append("index chunks need nonempty string chunk_id and text")
    if len(chunk_ids) != len(set(chunk_ids)):
        errors.append("duplicate chunk_id in index chunks")
    if not isinstance(ids, list) or ids != chunk_ids:
        errors.append("chunk_ids.json content/order differs from index chunks")
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
        errors.append("vector count/shape differs from chunk count")
    if vectors.ndim == 2 and vectors.shape[1] <= 0:
        errors.append("embedding dimension must be positive")
    if not np.issubdtype(vectors.dtype, np.number) or not np.isfinite(vectors).all():
        errors.append("embeddings contain NaN/Inf or nonnumeric values")
    if meta.get("n") != len(chunks) or (vectors.ndim == 2 and meta.get("dim") != vectors.shape[1]):
        errors.append("embeddings_meta count/dimension mismatch")
    if (manifest.get("n_chunks") != len(chunks) or manifest.get("n_parents") != len(parents)
            or manifest.get("n_docs") != len(documents)):
        errors.append("manifest chunk/parent/document count mismatch")
    if manifest.get("embedder") != meta.get("signature"):
        errors.append("embedder signature mismatch")

    source = manifest.get("corpus_source", "corpus_chunks_file")
    if source == "injected_chunks":
        hash_path = index_dir / "chunks.jsonl"
    elif source == "corpus_chunks_file":
        hash_path = corpus_path
        if corpus_path.is_file() and read_jsonl(corpus_path) != chunks:
            errors.append("corpus chunks differ in content/order from index chunks")
    else:
        errors.append(f"unknown corpus_source: {source}")
        hash_path = corpus_path
    if not hash_path.is_file():
        errors.append(f"source chunks missing: {hash_path}")

    missing = [key for key in REQUIRED_PROVENANCE if key not in manifest or manifest[key] is None or manifest[key] == ""]
    new_marker = any(key in manifest for key in ("corpus_sha256", "config_snapshot", "git_commit", "build_time"))
    legacy = not new_marker
    if strict and legacy:
        errors.append("strict mode requires complete provenance; legacy index is unverified")
    if new_marker and (missing or not meta.get("text_hash")):
        errors.append("new index has incomplete provenance: " + ", ".join(missing or ["embeddings_meta.text_hash"]))
    if new_marker and not missing and meta.get("text_hash"):
        if manifest["text_hash"] != meta["text_hash"]:
            errors.append("manifest/embeddings_meta text_hash mismatch")
        if manifest["embedder_signature"] != meta.get("signature"):
            errors.append("provenance embedder_signature mismatch")
        validate_provenance_metadata(manifest, errors)
        if hash_path.is_file() and manifest["corpus_sha256"] != sha256(hash_path):
            errors.append("corpus_sha256 mismatch")
        applied = {}
        if manifest.get("doc2query"):
            applied_path = index_dir / "doc2query_applied.json"
            if not applied_path.is_file():
                errors.append("doc2query provenance missing")
            else:
                applied = read_json(applied_path)
                if not isinstance(applied, dict):
                    errors.append("doc2query provenance must be an object")
                    applied = {}
        prefix = manifest.get("document_prefix", "")
        if not isinstance(prefix, str):
            errors.append("document_prefix must be a string")
        else:
            texts = []
            for row in chunks:
                text = row.get("text", "")
                extras = applied.get(row.get("chunk_id"), [])
                if not isinstance(extras, list) or not all(isinstance(item, str) for item in extras):
                    errors.append(f"invalid doc2query for {row.get('chunk_id')}")
                    continue
                if extras:
                    text += "\n" + "\n".join(extras)
                texts.append(prefix + text)
            if len(texts) == len(chunks) and content_hash(texts) != manifest["text_hash"]:
                errors.append("text_hash mismatch for final embedding inputs")
            snapshot = manifest.get("config_snapshot")
            if isinstance(snapshot, dict) and snapshot.get("document_prefix") != prefix:
                errors.append("config_snapshot document_prefix mismatch")
    return errors, legacy


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", type=Path, default=ROOT / "data/corpus")
    parser.add_argument("--index-dir", type=Path, default=ROOT / "data/index")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args(argv)
    try:
        errors, legacy = verify(args.corpus_dir, args.index_dir, strict=args.strict)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"FAIL: cannot verify index: {exc}", file=sys.stderr)
        return 1
    for error in errors:
        print(f"FAIL: {error}", file=sys.stderr)
    if errors:
        return 1
    if legacy:
        print("PASS structural integrity; LEGACY/UNVERIFIED build provenance (historical hashes unavailable)")
    else:
        print("PASS structural integrity and build provenance")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
