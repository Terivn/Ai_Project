# W1-B5 — External dataset license review (2026-12-04)

**Decision: UNVERIFIED — NOT USED.** This records the fallback in [Issue #19](https://github.com/Terivn/Ai_Project/issues/19). No questions were sampled, no `cid` mapping was attempted, and neither parquet file was used for training, indexing or evaluation.

## Provenance and artifact identity

[YuITC/Vietnamese-Legal-Documents](https://huggingface.co/datasets/YuITC/Vietnamese-Legal-Documents) declares `mit` in its dataset card and explicitly identifies [tmnam20/BKAI-Legal-Retrieval](https://huggingface.co/datasets/tmnam20/BKAI-Legal-Retrieval) as its raw data source. At the checked YuITC revision `a5195e351b08074529795283c77b4c9787c727f9`, the repository's published LFS metadata and the local files match byte-for-byte by SHA256:

| Local file | Local SHA256 = published LFS OID | Published size |
|---|---|---:|
| `data/raw/parquet/yuitc_test.parquet` | `a5471bb0c7575f941f44514c65b7e838cdaa4694ae4dbbb764ee1375073f021e` | 21,469,998 bytes |
| `data/raw/parquet/yuitc_corpus.parquet` | `1397158b9524ec8a5e36c78ce8bdf0d834d5b69750667fc8efbd51883b0bae35` | 128,361,741 bytes |

Published evidence: [YuITC file tree at the pinned revision](https://huggingface.co/datasets/YuITC/Vietnamese-Legal-Documents/tree/a5195e351b08074529795283c77b4c9787c727f9) and [Hugging Face tree API with LFS OIDs](https://huggingface.co/api/datasets/YuITC/Vietnamese-Legal-Documents/tree/a5195e351b08074529795283c77b4c9787c727f9?recursive=true&expand=true). The hash match establishes file identity, not usage rights.

## License gap

The upstream [BKAI-Legal-Retrieval dataset page](https://huggingface.co/datasets/tmnam20/BKAI-Legal-Retrieval) has no license declaration. Its [file tree at revision `276f9dce66055e033e0d7c6bf3e6e8d59e9e6d89`](https://huggingface.co/datasets/tmnam20/BKAI-Legal-Retrieval/tree/276f9dce66055e033e0d7c6bf3e6e8d59e9e6d89) contains `.gitattributes` and `archive.zip`, with no separate license file. The reviewed pages do not establish that the YuITC publisher can grant MIT rights to the upstream data. We therefore cannot verify permission to reuse these two parquet artifacts in this project.

To reopen the data path, the Technical Lead needs an upstream license or authorization covering the dataset and redistribution/derivative evaluation use, plus confirmation that it applies to the pinned artifacts. Dataset selection and evaluation design remain separate decisions. Until then these local files remain **UNVERIFIED — NOT USED** and are not committed.
