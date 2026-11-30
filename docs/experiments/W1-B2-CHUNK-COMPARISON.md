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

### Kết quả checkpoint 2026-12-01

Candidate corpus được tái tạo từ `data/raw/documents.jsonl` và chỉ ghi
`data/corpus_v2`/`data/index_v2`: 7 documents, **6.981** retrieval chunks và
1.216 parents. Số chunk cao hơn baseline 3.281 vì budget 120 token bao gồm
header/special tokens, tách Khoản → câu → token và không bỏ tail ngắn; đây không
phải mục tiêu cần tối ưu theo số lượng.

`python scripts/audit_chunks.py --chunks-path data/corpus_v2/chunks.jsonl
--corpus-audit --model-id sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
--tokenizer-revision e8f8c211226b894fcb81acc59f3b34ba3efd5f42 --token-budget 120`
đo bằng tokenizer thật: max 120 token, mean 93,98 token, 0 chunk >120, 0 chunk
>128/runtime limit, 0 empty, 0 duplicate text/ID, retained rate 100%. Có 0 chunk
dưới 20 token. Mười hai parent dài hơn 6.000 ký tự (max 12.498) vẫn lưu đầy đủ;
`token_count` lưu khớp tokenizer cho toàn bộ 6.981 chunks và 1.216 parents.

Đây là **corpus audit**, không phải index audit: dense candidate index/manifest,
retrieval và evaluation chưa tồn tại. `torch_python.dll` bị Windows Application
Control chặn (WinError 4551); thử khởi tạo SentenceTransformer có thể treo, nên
đã dừng process do tác vụ khởi tạo và không thay bằng hashing. Cần một môi trường
được phép nạp PyTorch/SentenceTransformer để build MiniLM thật, sau đó mới chạy
index audit và eval baseline/candidate cùng cấu hình.

## Evidence bổ sung sau review

- Unit tests dùng deterministic token-counter double, không dùng HF cache hay
  model weights. Exact-tokenizer verification nằm ở corpus/index audit nêu trên.
- Test `expand_parent` dựng Điều >6.000 ký tự, xác nhận retrieval trả parent đầy
  đủ và context budget loại parent vượt ngưỡng thay vì cắt dữ liệu lưu trữ.
- Hard split dùng token offsets của chuỗi gốc, không decode/re-encode fragment;
  regression test xác nhận raw fragment là substring của source.
- Build-index MiniLM kiểm tra model identity, prefix hiện tại là `none`, special
  tokens, runtime limit và budget trước embedding; fallback hashing tự động bị từ
  chối cho build candidate.

## Hạn chế và handoff

Kết quả audit Issue #7 dùng tokenizer snapshot upstream được phê duyệt, nhưng
không chứng minh tokenizer lịch sử lúc baseline build. Candidate chỉ có thể
được đề xuất thay baseline sau build/eval MiniLM thật; nếu runtime PyTorch bị
Windows Application Control chặn thì không thay bằng hashing và ghi BLOCKED.
Issue #9 chịu trách nhiệm integrity/provenance snapshot chính thức.
