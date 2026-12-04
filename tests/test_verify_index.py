"""Small deterministic integrity fixtures for index provenance."""

import json

import numpy as np
import pytest

from legal_rag.config import Settings
from legal_rag.index.embedder import HashingEmbedder
from legal_rag.index.retriever import LegalIndex
from legal_rag.types import Chunk
from scripts.verify_index import verify


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


@pytest.fixture
def built(tmp_path):
    corpus = tmp_path / "corpus"
    index = tmp_path / "index"
    corpus.mkdir()
    index.mkdir()
    chunks = [
        Chunk(chunk_id="law::a1::c0", doc_id="law", text="Quyền hợp pháp của công dân", article_no="1"),
        Chunk(chunk_id="law::a2::c0", doc_id="law", text="Nghĩa vụ chung của công dân", article_no="2"),
    ]
    (corpus / "chunks.jsonl").write_text(
        "".join(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n" for chunk in chunks), encoding="utf-8"
    )
    (corpus / "documents.jsonl").write_text('{"doc_id":"law","title":"Luật thử"}\n', encoding="utf-8")
    (index / "parents.jsonl").write_text("", encoding="utf-8")
    settings = Settings(root_dir=tmp_path, data_dir=tmp_path, corpus_dir=corpus, index_dir=index,
                        embedder="hashing", hashing_dim=32)
    LegalIndex.build(settings, embedder=HashingEmbedder(32), progress=False)
    return corpus, index


def test_new_index_has_complete_verifiable_metadata(built):
    corpus, index = built
    assert verify(corpus, index, strict=True) == ([], False)
    manifest = json.loads((index / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["text_hash"] and manifest["corpus_sha256"]
    assert manifest["git_commit"] and manifest["build_time"]
    assert "llm_api_key" not in manifest["config_snapshot"]


def test_vector_count_and_id_order_mismatch(built):
    corpus, index = built
    vectors = np.load(index / "embeddings.npy", allow_pickle=False)
    np.save(index / "embeddings.npy", vectors[:1])
    ids = json.loads((index / "chunk_ids.json").read_text(encoding="utf-8"))
    write_json(index / "chunk_ids.json", ids[::-1])
    errors, _ = verify(corpus, index, strict=True)
    assert any("vector count" in error for error in errors)
    assert any("content/order" in error for error in errors)


def test_duplicate_id_rejected(built):
    corpus, index = built
    rows = [json.loads(line) for line in (index / "chunks.jsonl").read_text(encoding="utf-8").splitlines()]
    rows[1]["chunk_id"] = rows[0]["chunk_id"]
    (index / "chunks.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    assert any("duplicate chunk_id" in error for error in verify(corpus, index)[0])


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_nonfinite_vectors_rejected(built, bad):
    corpus, index = built
    vectors = np.load(index / "embeddings.npy", allow_pickle=False)
    vectors[0, 0] = bad
    np.save(index / "embeddings.npy", vectors)
    assert any("NaN/Inf" in error for error in verify(corpus, index)[0])


def test_hash_mismatch_rejected(built):
    corpus, index = built
    manifest = json.loads((index / "manifest.json").read_text(encoding="utf-8"))
    manifest["text_hash"] = "wrong"
    manifest["corpus_sha256"] = "wrong"
    write_json(index / "manifest.json", manifest)
    errors, _ = verify(corpus, index, strict=True)
    assert any("text_hash" in error for error in errors)
    assert any("corpus_sha256" in error for error in errors)


def test_legacy_is_explicit_and_strict_fails(built):
    corpus, index = built
    manifest = json.loads((index / "manifest.json").read_text(encoding="utf-8"))
    for field in ("text_hash", "corpus_sha256", "config_snapshot", "git_commit", "build_time",
                  "token_stats", "embedder_signature", "corpus_source"):
        manifest.pop(field)
    write_json(index / "manifest.json", manifest)
    meta = json.loads((index / "embeddings_meta.json").read_text(encoding="utf-8"))
    meta["text_hash"] = ""
    write_json(index / "embeddings_meta.json", meta)
    assert verify(corpus, index) == ([], True)
    assert any("legacy" in error for error in verify(corpus, index, strict=True)[0])


def test_doc2query_text_hash_is_reconstructed(built):
    corpus, index = built
    settings = Settings(root_dir=corpus.parent, data_dir=corpus.parent, corpus_dir=corpus,
                        index_dir=index, embedder="hashing", hashing_dim=32)
    LegalIndex.build(settings, embedder=HashingEmbedder(32),
                     doc2query={"law::a1::c0": ["câu hỏi mở rộng"]}, progress=False)
    assert verify(corpus, index, strict=True) == ([], False)
