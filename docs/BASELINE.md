# Baseline index snapshots — 2026-12-04

**Quyết định hiện tại:** giữ `data/index` (3.281 retrieval chunks) làm index phục vụ mặc định. Candidate B2 chưa thay baseline. Không trộn số liệu giữa các snapshot.

| Snapshot | Retrieval chunks | Full parents | Trạng thái |
|---|---:|---:|---|
| v0.2.1 trong audit trước | 3.131 | chưa xác minh | Chỉ là số liệu lịch sử của [Issue #9](https://github.com/Terivn/Ai_Project/issues/9); không tìm thấy artifact gốc để kiểm chứng độc lập |
| Frozen baseline đang phục vụ | 3.281 | 697 | Có artifact trong `data/corpus`, `data/index`; build provenance lịch sử thiếu |
| MiniLM candidate B2 | 6.981 | 1.216 | Artifact local riêng `data/corpus_v2`, `data/index_v2`; [báo cáo B2](experiments/W1-B2-CANDIDATE-INDEX-EVALUATION-2026-12-03.md) |

## Frozen baseline 3.281

Đo lại ngày 2026-12-04 trên code revision `80e6bbbb7c7c2c66eeed72ea7f8f1c56396dc7a9`. `data/index/manifest.json` ghi 3.281 chunks, 7 documents, 697 parents, `doc2query=false`; `embeddings.npy` có 3.281 vector × 384 chiều, signature `st-sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`. `embeddings_meta.json` có `text_hash` rỗng; manifest không có corpus hash, config snapshot hoặc git revision của lần build gốc. `created_at` trong embeddings metadata là `2026-11-19T06:33:44+00:00`, nhưng không chứng minh code/weights gốc.

| Artifact | SHA256 |
|---|---|
| `data/corpus/chunks.jsonl` và `data/index/chunks.jsonl` | `63538aa609499e16fad43233ae1ef78da1e1978b42566447eef4a5abcda33f1a` |
| `data/index/manifest.json` | `61473b7101fda679ca1694f099957e5f03b0019f6ae6b62a49ff29f778f80ebc` |
| `data/index/embeddings.npy` | `87c7003e9f57b04561a1dc3c3ddaf40ccd2a69e6e54323005bc8dae3c7ec3318` |

`python scripts/verify_index.py` xác nhận cấu trúc, thứ tự ID, số vector và số parent; trạng thái provenance được báo **LEGACY/UNVERIFIED**. `--strict` không chấp nhận baseline vì metadata lịch sử thiếu. Không bổ sung provenance suy đoán vào frozen index.

### Tokenizer audit hồi cứu

Chạy `scripts/audit_chunks.py` ngày 2026-12-04 trên WSL Ubuntu 24.04, Python 3.12.3, với tokenizer MiniLM snapshot `e8f8c211226b894fcb81acc59f3b34ba3efd5f42` (`tokenizer.json` SHA256 `2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8`). Kết quả: 1.649 chunks dài hơn 900 ký tự, độ dài lớn nhất 1.893 ký tự; 2.927 chunks vượt 128 token, tối đa 560 token. Phương pháp tính tổng token trước truncation là 756.852, số token vượt giới hạn 128 là 349.697; tỷ lệ token trong giới hạn là **53,80%**. Đây là tỷ lệ token theo phép audit, **không phải tỷ lệ thông tin pháp lý được giữ**. Tokenizer/weights khi build baseline gốc chưa được xác minh là cùng revision này.

## Candidate B2 6.981

Theo [thực nghiệm B2 ngày 2026-12-03](experiments/W1-B2-CANDIDATE-INDEX-EVALUATION-2026-12-03.md), candidate build trên code `510482ccd1e8111df8a4e86603347ddb56c121b3`, MiniLM snapshot `e8f8c211226b894fcb81acc59f3b34ba3efd5f42`, budget tổng 120 token, overlap 16, runtime limit 128, không doc2query, 6.981 × 384 vector. Corpus chunks SHA256 `fd9fcdcf81d4de7b2ea9898568863287baff7d17bdc3b895b3d09d6afb44f059`; index manifest SHA256 `690d649047612ee830ed4f9c3cacd8fcf3e2651188df454e6bb9e0ed1a134931`; embeddings SHA256 `07647d5f86708b77dcfe5b1016e144aeef890cb32f8f36b530a277d3d360efa8`. Các hash này mô tả artifact local B2, không phải baseline mặc định và không được commit.

Candidate tăng 3.700 chunks do chunk theo Điều/Khoản với giới hạn token 120, khác với ranh giới theo ký tự của baseline. So sánh cùng 30 câu **development set** trong báo cáo B2 cho thấy Recall@10 bằng nhau nhưng MRR@10, Hit@1 và citation F1 của candidate thấp hơn. Không dùng số 3.131 của v0.2.1 để suy ra thay đổi của candidate.

Quyết định giữ baseline hiện chỉ là tạm thời. Candidate chưa chứng minh được cải thiện trên bộ dev tại checkpoint thực nghiệm B2. Cần so sánh lại hai chỉ mục dưới cùng cấu hình retrieval tích hợp và protocol C6 trước khi quyết định thay index mặc định.

Index build mới sau B3 ghi `text_hash`, `corpus_sha256`, `config_snapshot` allowlist, `git_commit`, `build_time`, counts, token stats và embedder signature. `scripts/verify_index.py --strict` dùng cho index mới; quy ước này không hồi tố cho hai artifact lịch sử trên.

Strict verification kiểm tra cấu trúc index và tính nhất quán của provenance đã ghi nhận, bao gồm hash corpus và final embedding inputs. Kết quả PASS không tự chứng minh nguồn gốc lịch sử của model weights hoặc tính đúng tuyệt đối của từng vector embedding.
