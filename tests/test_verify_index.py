"""Small deterministic integrity fixtures for index provenance."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from legal_rag.config import Settings
from legal_rag.index.embedder import HashingEmbedder
from legal_rag.index.embedder import content_hash
from legal_rag.index import retriever as retriever_module
from legal_rag.index.retriever import LegalIndex
from legal_rag.types import Chunk
from scripts.verify_index import main, verify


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


def test_manifest_document_count_mismatch(built):
    corpus, index = built
    manifest = json.loads((index / "manifest.json").read_text(encoding="utf-8"))
    manifest["n_docs"] += 1
    write_json(index / "manifest.json", manifest)
    assert any("document count" in error for error in verify(corpus, index, strict=True)[0])


def test_explicit_empty_chunks_do_not_fall_back_to_corpus(built):
    corpus, index = built
    settings = Settings(root_dir=corpus.parent, data_dir=corpus.parent, corpus_dir=corpus,
                        index_dir=index, embedder="hashing", hashing_dim=32)
    before = (index / "manifest.json").read_bytes()
    with pytest.raises(RuntimeError, match="chunk"):
        LegalIndex.build(settings, embedder=HashingEmbedder(32), chunks=[], progress=False)
    assert (index / "manifest.json").read_bytes() == before


def test_unavailable_git_revision_fails_before_encode_or_artifact_write(built, monkeypatch):
    corpus, index = built
    settings = Settings(root_dir=corpus.parent, data_dir=corpus.parent, corpus_dir=corpus,
                        index_dir=index, embedder="hashing", hashing_dim=32)
    before = {name: (index / name).read_bytes() for name in
              ("manifest.json", "embeddings.npy", "bm25.pkl")}

    class NoEncode(HashingEmbedder):
        def encode_documents(self, texts):
            raise AssertionError("encoder must not be called")

    def unavailable():
        raise RuntimeError("revision unavailable")

    monkeypatch.setattr(retriever_module, "_build_revision", unavailable)
    with pytest.raises(RuntimeError, match="revision unavailable"):
        LegalIndex.build(settings, embedder=NoEncode(32), progress=False)
    assert all((index / name).read_bytes() == contents for name, contents in before.items())


def test_applied_doc2query_is_limited_verified_and_removed(built):
    corpus, index = built
    settings = Settings(root_dir=corpus.parent, data_dir=corpus.parent, corpus_dir=corpus,
                        index_dir=index, embedder="hashing", hashing_dim=32)
    questions = [f"truy vấn {i}" for i in range(4)]
    LegalIndex.build(settings, embedder=HashingEmbedder(32),
                     doc2query={"law::a1::c0": questions}, progress=False)
    path = index / "doc2query_applied.json"
    assert json.loads(path.read_text(encoding="utf-8")) == {"law::a1::c0": questions[:3]}
    assert verify(corpus, index, strict=True) == ([], False)
    write_json(path, {"law::a1::c0": ["tampered"]})
    assert any("text_hash mismatch" in error for error in verify(corpus, index, strict=True)[0])
    LegalIndex.build(settings, embedder=HashingEmbedder(32), progress=False)
    assert not path.exists()
    assert verify(corpus, index, strict=True) == ([], False)


def test_document_prefix_is_hashed_and_strictly_verified(built, monkeypatch):
    corpus, index = built
    model = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    settings = Settings(root_dir=corpus.parent, data_dir=corpus.parent, corpus_dir=corpus,
                        index_dir=index, embedder="st", st_model=model, chunk_token_budget=120)
    counter = SimpleNamespace(runtime_limit=128, model_id=model,
                              count=lambda text: len(text.split()) + 2)
    monkeypatch.setattr(retriever_module, "load_sentence_transformer_token_counter",
                        lambda *args, **kwargs: counter)

    class FakeSentenceTransformer:
        name = "fake-st"
        signature = f"st-{model}"
        runtime_limit = 128
        document_prefix = "passage: "

        def encode_documents(self, texts):
            return np.ones((len(texts), 4), dtype=np.float32)

    LegalIndex.build(settings, embedder=FakeSentenceTransformer(), progress=False)
    manifest = json.loads((index / "manifest.json").read_text(encoding="utf-8"))
    texts = [row["text"] for row in
             (json.loads(line) for line in (corpus / "chunks.jsonl").read_text(encoding="utf-8").splitlines())]
    assert manifest["text_hash"] == content_hash(["passage: " + text for text in texts])
    assert manifest["token_stats"]["max"] <= 120
    assert verify(corpus, index, strict=True) == ([], False)
    manifest["document_prefix"] = "query: "
    write_json(index / "manifest.json", manifest)
    assert any("text_hash mismatch" in error for error in verify(corpus, index, strict=True)[0])


@pytest.mark.parametrize("field,value", [
    ("git_commit", "short"),
    ("git_commit", "g" * 40),
    ("build_time", "not a timestamp"),
    ("build_time", "2026-12-05T16:15:43"),
])
def test_invalid_revision_or_build_time_is_rejected(built, field, value):
    corpus, index = built
    manifest = json.loads((index / "manifest.json").read_text(encoding="utf-8"))
    manifest[field] = value
    write_json(index / "manifest.json", manifest)
    assert any(field in error for error in verify(corpus, index, strict=True)[0])
    assert main(["--corpus-dir", str(corpus), "--index-dir", str(index), "--strict"]) == 1


@pytest.mark.parametrize("field,value", [
    ("embedder_signature", None),
    ("doc2query", True),
    ("document_prefix", "query: "),
    ("runtime_token_limit", 1),
    ("chunk_token_budget", 1),
])
def test_config_snapshot_missing_or_inconsistent(built, field, value):
    corpus, index = built
    manifest = json.loads((index / "manifest.json").read_text(encoding="utf-8"))
    if value is None:
        manifest["config_snapshot"].pop(field)
    else:
        manifest["config_snapshot"][field] = value
    write_json(index / "manifest.json", manifest)
    assert any("config_snapshot" in error for error in verify(corpus, index, strict=True)[0])


@pytest.mark.parametrize("stats", [
    {},
    {"method": "unknown", "min": None, "max": None, "mean": None},
    {"method": "not_measured", "min": 1, "max": None, "mean": None},
    {"method": "exact_tokenizer", "min": True, "max": 2, "mean": 1.5},
    {"method": "exact_tokenizer", "min": 1, "max": 2, "mean": float("nan")},
    {"method": "exact_tokenizer", "min": 1, "max": 2, "mean": 10 ** 400},
    {"method": "exact_tokenizer", "min": 3, "max": 2, "mean": 2.5},
    {"method": "exact_tokenizer", "min": 1, "max": 121, "mean": 100},
])
def test_invalid_token_statistics_are_rejected(built, stats):
    corpus, index = built
    manifest = json.loads((index / "manifest.json").read_text(encoding="utf-8"))
    manifest["token_stats"] = stats
    write_json(index / "manifest.json", manifest)
    assert any("token_stats" in error for error in verify(corpus, index, strict=True)[0])


@pytest.mark.parametrize("field,value", [
    ("chunk_id", ""), ("chunk_id", "  "), ("text", ""), ("text", " \t "),
])
def test_blank_chunk_id_or_text_is_rejected(built, field, value):
    corpus, index = built
    path = index / "chunks.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows[0][field] = value
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    assert any("nonempty string chunk_id and text" in error for error in verify(corpus, index, strict=True)[0])
