# W1-B2 — Token-budget chunking candidate

**Issue:** #8 · **Trạng thái:** checkpoint implementation, chưa chấp nhận thay
baseline · **Phụ thuộc:** PR Issue #7 (baseline audit và RED evidence).

## Thiết kế

Baseline cắt theo ký tự trước khi ghép context header. Vì vậy header, overlap
theo Khoản và sentence dài có thể làm input MiniLM vượt 128 token; audit của
Issue #7 đo được 2.927/3.281 chunks vượt ngưỡng. Candidate dùng
`tokenizer.json` của `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
trong HF cache, không load model weights. Ngân sách là 120 token, gồm header và
special tokens; hard limit cấu hình `sentence_bert_config.json` là 128.

Thứ tự tách là Khoản → câu → token ids. Overlap 16 token chỉ được áp dụng giữa
mảnh token của **cùng Khoản**. Parent `::full` giữ toàn bộ Điều; giới hạn prompt
thuộc `max_context_tokens`, không cắt dữ liệu lưu trữ.

## Tái hiện

```powershell
$PY = ".venv\Scripts\python.exe"
& $PY -m pytest tests/test_chunker.py -q
& $PY -m pytest tests/test_audit_chunks.py -q
```

Tokenizer artifacts phải có trong HF cache; ingest không được fallback sang
hashing nếu chúng thiếu. Có thể chuẩn bị artifacts bằng revision đã được phê
duyệt ở Issue #7, không tải model weights.

## Thực nghiệm candidate

Trước khi build phải ghi SHA256 baseline `data/corpus` và `data/index`. Chỉ được
ghi candidate vào `data/corpus_v2` và `data/index_v2`; không thay index chính.
Sau build chạy:

```powershell
& $PY scripts/audit_chunks.py --chunks-path data/index_v2/chunks.jsonl
```

So sánh tối thiểu: số chunk, max/mean token, số chunk >120 và >128 token,
chunk <20 token, duplicate/empty, dung lượng index, retrieval/answer metrics
và latency trên cùng corpus/configuration. Không điều chỉnh công thức để ép
số lượng chunk hoặc metric.

### Kết quả checkpoint 2026-11-30

Ingest candidate đã chạy read-only trên nguồn `data/raw/documents.jsonl` và chỉ
ghi `data/corpus_v2`/`data/index_v2`: 7 documents, 6.634 retrieval chunks và
1.216 parents. Character audit của `data/corpus_v2/chunks.jsonl` cho max 527,
mean 359,22 và 0 chunk >900 ký tự; duplicate text/ID đều 0. Đây **chưa** là
candidate index hoàn chỉnh: `torch_python.dll` bị Windows Application Control
chặn (WinError 4551), nên không thể chạy SentenceTransformer/MiniLM để build
dense index, manifest/embeddings metadata hay evaluation. Không dùng hashing để
thay thế. Vì vậy `audit_chunks.py` in character report rồi `BLOCKED` token audit
do candidate chưa có manifest/index metadata; đây không phải kết quả MiniLM
candidate.

## Hạn chế và handoff

Kết quả audit Issue #7 dùng tokenizer snapshot upstream được phê duyệt, nhưng
không chứng minh tokenizer lịch sử lúc baseline build. Candidate chỉ có thể
được đề xuất thay baseline sau build/eval MiniLM thật; nếu runtime PyTorch bị
Windows Application Control chặn thì không thay bằng hashing và ghi BLOCKED.
Issue #9 chịu trách nhiệm integrity/provenance snapshot chính thức.
