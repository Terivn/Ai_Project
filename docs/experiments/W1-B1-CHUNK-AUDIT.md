# W1-B1 — Chunk regression và baseline audit

- Owner: B
- Status: checkpoint for independent review; RED regression phase remains intentional
- Issue: [#7](https://github.com/Terivn/Ai_Project/issues/7)
- Source of truth: this experiment record for Issue #7; index provenance fields remain Issue #9 scope.

## Mục tiêu và phạm vi

Issue #7 tái hiện các lỗi kích thước chunk bằng regression test RED và đo baseline
index theo chế độ chỉ đọc. Phạm vi chỉ gồm test chunker, `scripts/audit_chunks.py`
và tài liệu này. Không sửa thuật toán chunking, không rebuild index, không thay đổi
corpus/index/evaluation; các thay đổi production thuộc Issue #8, còn integrity và
baseline provenance đầy đủ thuộc Issue #9.

## Baseline identity

| Trường | Giá trị |
|---|---|
| Main được dùng để khởi tạo nhánh | `922834e22ef45621673e3032ea49a4e52937f6f7` |
| Revision chạy audit ban đầu | `d0333cdcdbeb16404d8be62f0ca51e6619b66de1` |
| Index retrieval chunks | `data/index/chunks.jsonl` |
| SHA-256 chunks | `63538aa609499e16fad43233ae1ef78da1e1978b42566447eef4a5abcda33f1a` |
| SHA-256 embeddings | `87c7003e9f57b04561a1dc3c3ddaf40ccd2a69e6e54323005bc8dae3c7ec3318` |
| Model metadata | `st-sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| `doc2query` | `false` |
| Runtime limit theo config upstream hiện tại | 128 token (chưa chứng minh là artifact build baseline) |

Revision build index và revision tokenizer lúc build không có trong metadata hiện tại;
do đó không thể chứng minh snapshot tokenizer mới bất kỳ tương đương tuyệt đối với
baseline build.

## Decision record DR-01

Vấn đề: baseline có model identity nhưng không có revision tokenizer lúc build, khiến
token audit bị BLOCKED khi cache local thiếu snapshot. Các lựa chọn là giữ BLOCKED,
dùng `main` không pin, hoặc dùng revision upstream pin. Người dùng phê duyệt phương
án ba (D2): dùng revision
`e8f8c211226b894fcb81acc59f3b34ba3efd5f42`, có ngày trước metadata embeddings
`2026-11-19`, chỉ tải `tokenizer.json` và `sentence_bert_config.json` bằng
`hf_hub_download`.

Approval chỉ cho phép phương pháp audit read-only: không thay model hệ thống, không tải
weights, không rebuild/sửa baseline và không đổi Windows policy. Kết quả là phép đo
thực tế bằng tokenizer snapshot được phê duyệt, **không** là tái tạo lịch sử tuyệt đối
của tokenizer lúc build index.

## Phân tích nguyên nhân

`legal_rag/ingest/chunker.py` kiểm tra `len(body) <= max_chars` trước khi ghép
context header vào `Chunk.text`. Với Điều dài, tách Khoản cũng đo phần body trước
khi header được thêm. Khi overlap, thuật toán giữ Khoản cuối của nhóm cũ rồi ghép
Khoản tiếp theo mà không tái áp dụng ngân sách. Cuối cùng, ngân sách hiện hành là
ký tự, trong khi MiniLM dùng sequence limit 128 token.

## Regression evidence

Các fixture dùng tối thiểu hai Điều để parser đi theo structured article path.

| Test | Invariant | RED evidence hiện tại |
|---|---|---|
| `test_context_header_respects_max_chars` | Header và body riêng đều dưới 900, nhưng mọi output cuối cùng phải <= 900 | FAIL: header làm `chunk.text` overflow |
| `test_long_clause_split_respects_size_limit` | Khoản dài tạo mảnh không rỗng <= `max_chars * 1.1` | FAIL sau ghép header |
| `test_clause_overlap_respects_size_limit` | Overlap không tạo output > 900 ký tự | FAIL do ghép Khoản cũ/mới |
| `test_chunk_respects_offline_token_proxy_budget` | Mọi output dưới proxy budget | FAIL: `demo::a1::c0` là 179 > 128 proxy token |

Test thứ tư dùng proxy xác định `ceil(len(text) / 4)`, có tên và assertion nêu rõ
đây **không phải** token count MiniLM. Nó không phụ thuộc cache từng máy và không
khóa số lượng chunk đầu ra; exact-token verification là trách nhiệm audit khi có
snapshot phù hợp. Proxy này chỉ tái hiện heuristic hiện hành; Issue #8 phải thay hoặc
bổ sung invariant token thật, không bị khóa vào ngưỡng 512 ký tự.

## Phương pháp audit

Audit đọc `text` của retrieval chunks, bỏ record `chunk_id` kết thúc bằng `::full`,
không gọi ingest/build/encode và không đọc BM25 pickle. Character/duplicate audit
chạy trước token audit: tổng chunk, max/mean ký tự, số > 900, duplicate exact text,
duplicate ID, SHA-256 input và Git revision.

Exact token audit chỉ dùng `tokenizers.Tokenizer.from_file(tokenizer.json)` từ một
snapshot cache duy nhất cùng `sentence_bert_config.json`. Tokenizer JSON giữ
normalization, special-token post-processing và preprocessing của artifact; audit
gọi `no_truncation()` và `no_padding()`, sau đó `encode_batch`. Model này không có
passage prefix trong wrapper dự án. Effective limit đọc từ `max_seq_length` trong
config, không lấy mù quáng `model_max_length`.

Khi token audit complete, truncation rate là
`sum(max(0, count - runtime_limit)) / sum(count)`, với denominator là toàn bộ token
trước truncation. Audit in revision snapshot và SHA-256 của tokenizer/config. Nếu
metadata model mâu thuẫn, snapshot thiếu, hoặc artifact không đầy đủ, token audit
BLOCKED và exit khác 0; character evidence vẫn được in.

Nguồn artifact chính thức: [model files](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/tree/main)
và [sentence_bert_config.json](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/blob/main/sentence_bert_config.json).
Chuẩn bị snapshot đã được DR-01 phê duyệt:

```powershell
$PY = ".venv\Scripts\python.exe"
& $PY -c "from huggingface_hub import hf_hub_download; repo='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'; rev='e8f8c211226b894fcb81acc59f3b34ba3efd5f42'; [print(hf_hub_download(repo_id=repo, filename=f, revision=rev)) for f in ('tokenizer.json', 'sentence_bert_config.json')]"
```

Không dùng `snapshot_download`; chỉ hai artifact này được cache và không commit vào Git.

## Kết quả quan sát

| Chỉ số | Reference Issue #7 | Đo thực tế |
|---|---:|---:|
| Total retrieval chunks | 3.281 | 3.281 |
| Chunks > 900 ký tự | 1.649 | 1.649 |
| Max ký tự | 1.893 | 1.893 |
| Mean ký tự | — | 897,00 |
| Duplicate exact text / ID | — | 0 / 0 |
| Max / mean token | — | 560 / 230,68 |
| Chunks > 128 token | 2.927 | 2.927 |
| Total token trước truncation | — | 756.852 |
| Token bị cắt ở 128 | — | 349.697 |
| Retained / truncated token | ~53,8% retained | 53,80% / 46,20% |

Character measurements là observed evidence trên hash nêu trên. Các số token reference
không được coi là kết quả đo lại cho đến khi audit hoàn tất. Audit DR-01 hoàn tất bằng
snapshot `e8f8c211226b894fcb81acc59f3b34ba3efd5f42`: tokenizer SHA-256
`2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8`, config SHA-256
`70f4448f31320443fe3557cacea5abf2dcc4915dda8c80646bec9f3bb0aa5a1f`, `tokenizers 0.23.3`
và `huggingface_hub 2.5.0`. Audit chạy tại base revision `dd5e89a…` khi worktree còn
dirty; hash corpus/index không đổi, nhưng kết quả không được gán cho một commit audit
chưa tồn tại ở thời điểm chạy.

Raw audit rút gọn (exit 0) với `--tokenizer-revision e8f8c211226b894fcb81acc59f3b34ba3efd5f42`:

```text
total_chunks: 3281
max_characters: 1893
chunks_over_900_characters: 1649
model_identity: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
tokenizer_snapshot_revision: e8f8c211226b894fcb81acc59f3b34ba3efd5f42
runtime_sequence_limit: 128
max_tokens: 560
mean_tokens: 230.68
chunks_over_128_tokens: 2927
total_tokens_before_truncation: 756852
total_tokens_truncated_at_runtime_limit: 349697
retained_token_rate_percent: 53.80
```

Test evidence trên Windows/Python 3.12.10 tại base `dd5e89a…` dirty: `pytest
tests/test_audit_chunks.py -q` exit 0 (`13 passed`); `pytest tests/test_chunker.py
-q` exit 1 (`4 passed, 4 failed` intentional RED); full `pytest -q` exit 1 (`79
passed, 4 failed` cùng bốn RED, không có unexpected failure).

## Permanent audit tests

`tests/test_audit_chunks.py` chạy không network, không cache thật và không PyTorch. Nó
kiểm tra ngưỡng 900/901, duplicate text/ID, loại parent, thiếu file/JSONL invalid/tập
rỗng/field invalid, metadata mismatch, character report khi tokenizer unavailable,
ngưỡng token 128/129, denominator/truncation-retained rate, snapshot selection nhiều
revision và tokenizer/config invalid. Các fixture tokenizer là mock evidence; exact result ở
bảng trên chỉ đến từ audit snapshot thật.

## Tái hiện

```powershell
$PY = ".venv\Scripts\python.exe"
& $PY -m pytest tests/test_chunker.py -q
& $PY -m pytest -q
& $PY scripts/audit_chunks.py --tokenizer-revision e8f8c211226b894fcb81acc59f3b34ba3efd5f42
```

Kỳ vọng checkpoint RED: bốn test mới fail đúng invariant và các test cũ pass. Audit
in character evidence và `token_audit_status: COMPLETE` sau khi hai artifact DR-01 có
trong cache. Nếu revision không được chỉ định, default an toàn chỉ chọn khi có đúng một
snapshot complete; nhiều snapshot sẽ BLOCKED thay vì chọn tùy tiện.

## Hạn chế và handoff

Windows Application Control từng chặn PyTorch, nhưng tokenizer-only audit không import
PyTorch. Blocker cache đã được DR-01 giải quyết. Limitation còn lại là provenance revision
của tokenizer lúc build index chưa có; không đổi chính sách hệ điều hành và không tải
model weights.

Issue #8 cần sửa chunker theo token budget, enforce limit sau header và sửa overlap;
sau quyết định về revision tokenizer, chạy lại audit exact trên baseline và candidate.
Issue #9 cần ghi Git/config/tokenizer provenance vào index metadata để loại bỏ limitation
này trong các snapshot sau.
