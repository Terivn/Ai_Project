# W1-B2 — MiniLM candidate index evaluation (2026-12-03)

- Owner: W1-B2 implementation.
- Status: VERIFIED for this development-set run; baseline replacement remains a separate decision.
- Source of truth: this run's candidate artifacts, [baseline evaluator JSON](artifacts/W1-B2/baseline-results.json), [candidate evaluator JSON](artifacts/W1-B2/candidate-results.json) and SHA256 below.
- Related: [Issue #8](https://github.com/Terivn/Ai_Project/issues/8), [PR #29](https://github.com/Terivn/Ai_Project/pull/29), [W1-B2 implementation record](W1-B2-CHUNK-COMPARISON.md).

## Protocol and environment

Run on code revision `510482ccd1e8111df8a4e86603347ddb56c121b3` in Ubuntu 24.04 / WSL2, Python 3.12.3, PyTorch 2.5.1+cpu, sentence-transformers 5.1.2, tokenizers 0.22.2, NumPy 2.5.5. Windows Application Control blocked PyTorch on Windows; the isolated WSL environment loaded and encoded with the real MiniLM model. Its cached snapshot revision was `e8f8c211226b894fcb81acc59f3b34ba3efd5f42`; `model.safetensors` SHA256 was `eaa086f0ffee582aeb45b36e34cdd1fe2d6de2bef61f8a559a1bbc9bd955917b`.

The existing `data/corpus_v2` was reused after exact-tokenizer audit; `data/index_v2` was built with `LEGAL_RAG_EMBEDDER=st`, `LEGAL_RAG_CHUNK_TOKENIZER_REVISION=e8f8c211226b894fcb81acc59f3b34ba3efd5f42`, token budget 120, overlap 16, `doc2query=false`. No ingest or build wrote to default baseline paths. Candidate manifest records MiniLM, runtime limit 128, budget 120 and no document prefix; `embeddings.npy` loads as 6,981 × 384 with the MiniLM signature.

Both indices were evaluated with the repository's `Evaluator` on the same **development set** `data/eval/questions.jsonl` (30 questions: 25 answerable, 5 out-of-domain; SHA256 `68d19c6089f7bf812a8b4eeccbfadf771554cde089a88598ed7be75fd5559844`). Each run used the same code revision, WSL environment, pinned MiniLM query encoder, `embedder=st`, `llm_provider=extractive`, heuristic reranker, RRF fusion, default confidence threshold 0.60 and `k=10`. The first three questions were sent to `answerer.ask(..., top_k=10)` as warmup before `Evaluator.run(..., k=10)`. No evaluation metric or scoring rule was changed.

The original evaluator JSON files verify `embedder=st`, `llm_provider=extractive`, `reranker=heuristic`, `fusion=rrf`, `min_confidence=0.60`, `top_k_final=6`, and evaluation `k=10` for both runs. At code revision `510482c`, article-level ranking was not integrated and `expand_parent` defaulted to `false`. The JSON does not record the effective `expand_parent` value or the warmup calls; those parts of the reported protocol cannot be independently verified from these files alone.

The baseline index predates tokenizer provenance in its manifest. Its original build revision/weights cannot be proven identical to the pinned snapshot; the table compares the **existing frozen baseline** with this candidate under the same query runtime. Latency is one local pass, not a performance guarantee.

## Results

| Measure | Existing baseline | MiniLM candidate |
|---|---:|---:|
| Retrieval chunks | 3,281 | 6,981 |
| Full parents | 697 | 1,216 |
| Index size, bytes | 25,467,957 | 33,579,407 |
| Mean / max tokens per chunk, pinned tokenizer | 230.68 / 560 | 93.98 / 120 |
| Chunks above runtime limit 128 | 2,927 | 0 |
| Empty / duplicate IDs / duplicate text | 0 / 0 / 0 | 0 / 0 / 0 |
| Chunks below 20 tokens | not measured here | 0 (0.00%) |
| Recall@10 | 0.9600 | 0.9600 |
| MRR@10 | 0.9333 | 0.9033 |
| Hit@1 | 0.9200 | 0.8800 |
| Citation F1 | 0.9067 | 0.8800 |
| Answer contains rate | 0.9200 | 0.8800 |
| Refusal accuracy | 1.0000 | 1.0000 |
| Latency mean / p50 / p95, ms | 197.79 / 183.93 / 267.84 | 156.89 / 154.21 / 217.91 |

The candidate has 3,700 more chunks (+112.8%) and a 31.8% larger index. The 120-token **total** budget includes header and special tokens, then splits by Khoản → sentence → token while retaining short legal tails; the baseline used character-based chunks averaging 230.68 tokens under the pinned audit tokenizer. The increase is an expected result of the changed boundary, not a target count imposed on the data.

On this development-set run, the candidate did not demonstrate an improvement over the existing baseline. Recall@10 and refusal accuracy were unchanged, while MRR@10, Hit@1, citation F1 and answer contains rate were numerically lower. The differences in Hit@1 and answer contains rate each correspond to a net difference of one answerable question out of 25. This small development set does not establish a general degradation in retrieval or answer quality.

The candidate index was 31.8% larger and showed lower measured latency in a single local run. These observations do not establish statistical significance or a general performance advantage.

The current decision is provisional: retain the frozen baseline as the serving index until both indices can be evaluated using the same integrated retrieval configuration, including article-level ranking and parent expansion, after the relevant changes in PR #22 and PR #28 are integrated. The final comparison should use the agreed C2 metric definitions and the C6 evaluation protocol.

## Raw evaluator evidence and per-question comparison

The original WSL evaluator files were copied byte-for-byte after SHA256 verification:

| Run | Artifact | SHA256 |
|---|---|---|
| Baseline | [baseline-results.json](artifacts/W1-B2/baseline-results.json) | `b7b670f1584eb0059f124e749ec63042136df835a81554e6c5560b63f73ed707` |
| Candidate | [candidate-results.json](artifacts/W1-B2/candidate-results.json) | `dcad1fb0d89f800754191373b4cc79b05aa0a207438b22b26ae43ea419deda8f` |

Both files have 30 matching IDs, questions, answerability labels, document IDs and gold article lists, matching `data/eval/questions.jsonl` at the SHA256 above. Their recorded settings and evaluation `k=10` match. The following are all changed values for the requested metrics; unchanged values are omitted.

| Question | Metric | Baseline | Candidate |
|---|---|---:|---:|
| q10 | `hit@1` | 1 | 0 |
| q10 | `contains_all` | 1 | 0 |
| q10 | `citation_f1` | 1 | 0 |
| q10 | `mrr@10` | 1 | 0.3333 |
| q18 | `contains_all` | 0 | 1 |
| q18 | `citation_f1` | 0.6667 | 1 |
| q19 | `contains_all` | 1 | 0 |
| q20 | `recall@10` | 0 | 1 |
| q20 | `mrr@10` | 0 | 0.25 |
| q25 | `recall@10` | 1 | 0 |
| q25 | `mrr@10` | 0.3333 | 0 |

Across the 25 answerable questions, `hit@1` improved on 0 and declined on 1 (net −1); `contains_all` improved on 1 and declined on 2 (net −1); `citation_f1` improved on 1 and declined on 1 (net −0.6667 sum of per-question scores); `recall@10` improved on 1 and declined on 1 (net 0); and `mrr@10` improved on 1 and declined on 2 (net −0.75 sum of per-question scores). Thus the aggregate difference does not mean only one question changed.

Citation metrics in this experiment use the evaluator implementation at revision `510482c`. The C2 changes to gold-article citation recall and deduplication were not applied. These values should not be directly compared with the final C6 results unless both indices are evaluated under the same metric definitions.

Potential test conflicts with PR #22/#23 are deferred to their integration. This B2 branch retains its existing regression tests and does not import either PR's code.

## Acceptance checklist for Issue #8

| Criterion | Evidence | Status |
|---|---|---|
| Real MiniLM tokenizer; header and special tokens within 120, runtime 128 | Index audit: 6,981 chunks, max 120, 0 above budget/runtime; tokenizer JSON SHA256 `2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8` | PASS |
| No empty chunks; fewer than 1% below 20 tokens | 0 empty; 0/6,981 below 20 | PASS |
| No duplicate ID or exact text | 0 / 0 in index audit and read-only inspection | PASS |
| Full parent storage and expansion contract | All 1,216 stored parents matched parsed source Điều and tokenizer count; existing regression tests cover expansion beyond context budget | PASS |
| Real dense candidate index | Build succeeded with MiniLM, 6,981 × 384 vectors, correct signature; no hashing fallback | PASS |
| Frozen baseline integrity | All 12 required SHA256 values matched before/after, listed below | PASS |
| Baseline/candidate comparison and index decision | Same dev set/runtime/config; table above; recommendation to keep baseline | PASS |

## Reproduction and evidence limits

Build used the existing candidate corpus and the project's `python -m legal_rag build-index` with `LEGAL_RAG_CORPUS_DIR=data/corpus_v2`, `LEGAL_RAG_INDEX_DIR=data/index_v2`, `LEGAL_RAG_EMBEDDER=st`, `LEGAL_RAG_CHUNK_TOKENIZER_REVISION=e8f8c211226b894fcb81acc59f3b34ba3efd5f42` and an isolated HF cache pinned to that revision. Run `scripts/audit_chunks.py --chunks-path data/index_v2/chunks.jsonl --tokenizer-revision e8f8c211226b894fcb81acc59f3b34ba3efd5f42` against the built index. For each index, construct the same `Evaluator(settings)`, warm up its `answerer` on the first three dev questions at top-k 10, then call `Evaluator.run(questions_path, k=10)` with a separate output directory. The evaluator's output JSON SHA256 values were baseline `b7b670f1584eb0059f124e749ec63042136df835a81554e6c5560b63f73ed707` and candidate `dcad1fb0d89f800754191373b4cc79b05aa0a207438b22b26ae43ea419deda8f`.

This is a 30-question **development** comparison, not an independent test set. The baseline's original tokenizer/weights provenance is unavailable, so its retrospective token audit is not proof of the historical build configuration. The PyTorch Windows policy remains in force; WSL resolved the execution blocker for this run without changing that policy.

PR #22 has been integrated into the target main branch. Integration of A1 and B2 does not retroactively change the historical evaluation at revision 510482c. The baseline-retention decision remains provisional until both indices are evaluated under the same final integrated configuration and agreed evaluation protocol.

## Baseline SHA256 protection

These values were recorded before the WSL build and matched after build/evaluation:

| Path | SHA256 before = after |
|---|---|
| `data/corpus/chunks.jsonl` | `63538aa609499e16fad43233ae1ef78da1e1978b42566447eef4a5abcda33f1a` |
| `data/corpus/documents.jsonl` | `9ef182a1082d7c5d8781d82e3507a0c9a6cb86d5422350d616917a6a93ba94d7` |
| `data/index/bm25.pkl` | `a892f666d1faa2a3639c7a3719c25ebed7b027199cdb0a4bfa1ba569d84664cb` |
| `data/index/bm25_meta.json` | `ea6d4b43514525a0478741fa68f8c2e390e270f7d89fa8997867768195c885f5` |
| `data/index/chunk_ids.json` | `8fa0d3224492147f18ff20fe16f869c82bc44839eb067e855ae4022fcf3ca3eb` |
| `data/index/chunks.jsonl` | `63538aa609499e16fad43233ae1ef78da1e1978b42566447eef4a5abcda33f1a` |
| `data/index/embeddings.npy` | `87c7003e9f57b04561a1dc3c3ddaf40ccd2a69e6e54323005bc8dae3c7ec3318` |
| `data/index/embeddings_meta.json` | `f8beb6fd41acb940d113018d923c4b147a67a1e6879380aa0a96aec5cea13645` |
| `data/index/manifest.json` | `61473b7101fda679ca1694f099957e5f03b0019f6ae6b62a49ff29f778f80ebc` |
| `data/index/parents.jsonl` | `f6e6d6fe95083fad897afe084ed2ac64c9219bcf7e32f1800f88ba008a52cee8` |
| `data/raw/documents.jsonl` | `5b98bbd1905fa1e1158e3fcd15857a46d90f030995405811909a1100e6928ac1` |
| `data/eval/questions.jsonl` | `68d19c6089f7bf812a8b4eeccbfadf771554cde089a88598ed7be75fd5559844` |
