"""Unit tests for the read-only chunk audit; all tokenizer evidence here is mocked."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from scripts import audit_chunks


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[object]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _write_metadata(directory: Path, *, manifest_model: str = "st-org/model", signature: str = "st-org/model") -> None:
    _write_json(directory / "manifest.json", {"embedder": manifest_model, "doc2query": False})
    _write_json(directory / "embeddings_meta.json", {"signature": signature})


def _write_snapshot(cache: Path, revision: str, *, config: dict[str, object] | None = None) -> Path:
    snapshot = cache / "models--org--model" / "snapshots" / revision
    snapshot.mkdir(parents=True)
    tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "xin": 1}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.save(str(snapshot / "tokenizer.json"))
    _write_json(
        snapshot / "sentence_bert_config.json",
        {"max_seq_length": 128} if config is None else config,
    )
    return snapshot


class _Encoding:
    def __init__(self, size: int) -> None:
        self.ids = [0] * size


class _FakeTokenizer:
    def no_truncation(self) -> None:
        return None

    def no_padding(self) -> None:
        return None

    def encode_batch(self, texts, add_special_tokens=True):
        assert add_special_tokens is True
        return [_Encoding(len(text)) for text in texts]


def _counter(limit: int = 128) -> audit_chunks.TokenCounter:
    return audit_chunks.TokenCounter(_FakeTokenizer(), "org/model", "mock", "token", "config", limit, {})


def test_read_retrieval_chunks_counts_duplicates_excludes_parent_and_boundary(tmp_path: Path):
    chunks = tmp_path / "chunks.jsonl"
    _write_jsonl(
        chunks,
        [
            {"chunk_id": "a::c0", "text": "x" * 900},
            {"chunk_id": "b::c0", "text": "same"},
            {"chunk_id": "b::c0", "text": "same"},
            {"chunk_id": "a::full", "text": "parent"},
            {"chunk_id": "c::c0", "text": "x" * 901},
        ],
    )
    rows = audit_chunks.read_retrieval_chunks(chunks)
    assert len(rows) == 4
    assert sum(len(row["text"]) > 900 for row in rows) == 1
    assert len(rows) - len({row["text"] for row in rows}) == 1
    assert len(rows) - len({row["chunk_id"] for row in rows}) == 1


@pytest.mark.parametrize(
    "contents",
    [None, "", "not-json\n", '[]\n', '{"chunk_id": "id"}\n', '{"chunk_id": 1, "text": "x"}\n'],
)
def test_read_retrieval_chunks_rejects_missing_invalid_empty_or_bad_fields(
    tmp_path: Path, contents: str | None
):
    chunks = tmp_path / "chunks.jsonl"
    if contents is not None:
        chunks.write_text(contents, encoding="utf-8")
    with pytest.raises(audit_chunks.AuditError):
        audit_chunks.read_retrieval_chunks(chunks)


def test_resolve_model_identity_rejects_metadata_mismatch():
    with pytest.raises(audit_chunks.AuditError, match="mâu thuẫn"):
        audit_chunks.resolve_model_identity(
            {"embedder": "st-org/model-a"}, {"signature": "st-org/model-b"}
        )


def test_token_counter_boundary_and_token_report_rates(capsys):
    counter = _counter()
    assert counter.count(["a" * 128, "b" * 129]) == [128, 129]
    audit_chunks.print_token_report(
        manifest={"doc2query": False}, counter=counter, token_lengths=[100, 128, 129, 200]
    )
    output = capsys.readouterr().out
    assert "chunks_over_128_tokens: 2" in output
    assert "total_tokens_before_truncation: 557" in output
    assert "total_tokens_truncated_at_runtime_limit: 73" in output
    assert "truncated_token_rate_percent: 13.11" in output
    assert "retained_token_rate_percent: 86.89" in output
    assert "truncation_denominator: total_tokens_before_truncation" in output


def test_locate_snapshot_selects_requested_revision_and_blocks_ambiguous_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    first = _write_snapshot(tmp_path, "revision-a")
    _write_snapshot(tmp_path, "revision-b")
    selected, revision = audit_chunks.locate_snapshot("org/model", "revision-a")
    assert selected == first
    assert revision == "revision-a"
    with pytest.raises(audit_chunks.AuditError, match="đúng một snapshot"):
        audit_chunks.locate_snapshot("org/model")


def test_load_token_counter_rejects_invalid_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    _write_snapshot(tmp_path, "invalid", config={})
    with pytest.raises(audit_chunks.AuditError, match="max_seq_length"):
        audit_chunks.load_token_counter("org/model", "invalid")


def test_load_token_counter_rejects_invalid_tokenizer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    snapshot = _write_snapshot(tmp_path, "invalid-tokenizer")
    (snapshot / "tokenizer.json").write_text("{not-json", encoding="utf-8")
    with pytest.raises(audit_chunks.AuditError, match="Không thể nạp tokenizer/config"):
        audit_chunks.load_token_counter("org/model", "invalid-tokenizer")


def test_main_preserves_character_report_when_tokenizer_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
):
    chunks = tmp_path / "chunks.jsonl"
    _write_jsonl(chunks, [{"chunk_id": "a::c0", "text": "x" * 901}])
    _write_metadata(tmp_path)
    monkeypatch.setattr(
        audit_chunks,
        "load_token_counter",
        lambda model, revision=None: (_ for _ in ()).throw(audit_chunks.AuditError("tokenizer unavailable")),
    )
    assert audit_chunks.main(["--chunks-path", str(chunks)]) == 2
    output = capsys.readouterr().out
    assert "total_chunks: 1" in output
    assert "chunks_over_900_characters: 1" in output
    assert "token_audit_status: BLOCKED" in output
    assert "token_audit_reason: tokenizer unavailable" in output


def test_corpus_audit_uses_explicit_model_without_index_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
):
    chunks = tmp_path / "chunks.jsonl"
    _write_jsonl(chunks, [{"chunk_id": "a::c0", "text": "x" * 121}])
    monkeypatch.setattr(audit_chunks, "load_token_counter", lambda model, revision=None: _counter())
    assert audit_chunks.main(
        ["--chunks-path", str(chunks), "--corpus-audit", "--model-id", "org/model", "--token-budget", "120"]
    ) == 0
    output = capsys.readouterr().out
    assert "audit_subject: corpus" in output
    assert "chunks_over_configured_budget: 1" in output
