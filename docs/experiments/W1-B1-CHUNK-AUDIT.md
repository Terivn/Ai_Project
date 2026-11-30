# W1-B1 — Chunk regression và baseline audit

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
snapshot phù hợp.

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
Nếu cần tải sau này, chỉ cần `tokenizer.json` và `sentence_bert_config.json` từ một
revision đã được phê duyệt; không cần weights. Chọn revision mới để diễn giải index
cũ là quyết định phương pháp cần được phê duyệt riêng.

## Kết quả quan sát

| Chỉ số | Reference Issue #7 | Đo thực tế |
|---|---:|---:|
| Total retrieval chunks | 3.281 | 3.281 |
| Chunks > 900 ký tự | 1.649 | 1.649 |
| Max ký tự | 1.893 | 1.893 |
| Mean ký tự | — | 897,00 |
| Duplicate exact text / ID | — | 0 / 0 |
| Chunks > 128 token | 2.927 | BLOCKED exact tokenizer |
| Retained token rate | ~53,8% | BLOCKED exact tokenizer |

Character measurements là observed evidence trên hash nêu trên. Các số token reference
không được coi là kết quả đo lại. Cache hiện không có snapshot MiniLM; môi trường có
`tokenizers 0.23.3` và `huggingface_hub 2.5.0`, nhưng không có hai artifact bắt buộc.

## Tái hiện

```powershell
$PY = ".venv\Scripts\python.exe"
& $PY -m pytest tests/test_chunker.py -q
& $PY -m pytest -q
& $PY scripts/audit_chunks.py
```

Kỳ vọng checkpoint RED: bốn test mới fail đúng invariant và các test cũ pass. Audit
in character evidence rồi `token_audit_status: BLOCKED` khi cache không có tokenizer
artifacts; đây không phải kết luận baseline an toàn.

## Hạn chế và handoff

Windows Application Control từng chặn PyTorch, nhưng tokenizer-only audit không import
PyTorch. Blocker hiện tại là thiếu snapshot tokenizer/config và thiếu provenance revision
của tokenizer đã build index, không phải thiếu model weights. Không thay đổi chính sách
hệ điều hành, không tải artifact ngoài scope checkpoint này.

Issue #8 cần sửa chunker theo token budget, enforce limit sau header và sửa overlap;
sau quyết định về revision tokenizer, chạy lại audit exact trên baseline và candidate.
Issue #9 cần ghi Git/config/tokenizer provenance vào index metadata để loại bỏ limitation
này trong các snapshot sau.
