# Kết quả đánh giá Legal-RAG

- Số câu hỏi: **30** (25 trả lời được, 5 ngoài miền)
- Chỉ mục: top-k = **10**

## Cấu hình chạy

| Mục | Giá trị |
|---|---|
| Thời điểm chạy (UTC) | `2026-12-06T03:21:55+00:00` |
| Git commit | `7a33a40f7e8e96a2af953dab678655ba9e99654c` |
| Trạng thái git | `clean` |
| Bộ câu hỏi | `data/eval/questions.jsonl` |
| sha256 bộ câu hỏi | `f2dbc8c6cf6c37c8` |
| Chế độ trả lời (cấu hình) | `extractive` |
| Chế độ trả lời (thực tế) | `extractive` |
| Phương thức truy hồi | `hybrid` |
| Embedder (cấu hình) | `auto` |
| Embedder (chỉ mục đã nạp) | `st-sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| Reranker | `heuristic` |
| LLM provider / model | `không dùng` |
| Warmup (câu đã chạy, không tính điểm) | `3` |
| sha256 manifest chỉ mục | `8ea5b356f4333b59` |
| Số chunk trong chỉ mục | `3281` |

## Truy hồi

| Thước đo | Giá trị |
|---|---:|
| Recall@10 | 1.0000 |
| Full recall@10 | 1.0000 |
| MRR@10 | 0.9733 |
| nDCG@10 | 0.9800 |
| Hit@1 | 0.9600 |

## Trích dẫn và câu trả lời

| Thước đo | Giá trị |
|---|---:|
| Citation precision | 0.9600 |
| Citation recall | 0.9600 |
| Citation F1 | 0.9600 |
| Tỷ lệ chứa thông tin vàng | 0.9600 |
| Tỷ lệ chứa đủ thông tin vàng | 0.9600 |
| Tỷ lệ trả lời câu hỏi có đáp án | 1.0000 |
| Tỷ lệ từ chối sai trên câu có đáp án | 0.0000 |

## Từ chối và độ trễ

| Thước đo | Giá trị |
|---|---:|
| Tỷ lệ trả lời câu hỏi có đáp án | 1.0000 |
| Độ chính xác từ chối câu ngoài miền | 1.0000 |
| Số câu ngoài miền từ chối đúng | 5 |
| Độ trễ trung bình (ms) | 173.2 |
| Độ trễ p50 / p95 (ms) | 163.6 / 231.6 |
| Độ trễ truy hồi trung bình / p50 / p95 (ms) | 167.8 / 159.9 / 221.5 |
| Độ trễ sinh câu trả lời trung bình / p50 / p95 (ms) | 5.4 / 4.4 / 10.4 |

## Chế độ sinh câu trả lời

| Thước đo | Giá trị |
|---|---|
| Số câu theo chế độ | extractive: 30 |
| Số câu LLM thực sự trả lời | 0 |
| Số câu LLM lỗi → fallback extractive | 0 |
| Lỗi LLM theo loại | không có |

## Chi tiết theo câu hỏi

| ID | Loại | Đúng Điều@1 | Recall@10 | MRR | Trích dẫn P | Đủ tin cậy |
|---|---|:---:|---:|---:|---:|:---:|
| q01 | lao-dong | ✓ | 1.00 | 1.00 | 1.00 | ✓ |
| q02 | lao-dong | ✓ | 1.00 | 1.00 | 1.00 | ✓ |
| q03 | lao-dong | ✓ | 1.00 | 1.00 | 1.00 | ✓ |
| q04 | lao-dong | ✓ | 1.00 | 1.00 | 1.00 | ✓ |
| q05 | lao-dong | ✓ | 1.00 | 1.00 | 1.00 | ✓ |
| q06 | lao-dong | ✓ | 1.00 | 1.00 | 1.00 | ✓ |
| q07 | lao-dong | ✓ | 1.00 | 1.00 | 1.00 | ✓ |
| q08 | hon-nhan | ✓ | 1.00 | 1.00 | 1.00 | ✓ |
| q09 | hon-nhan | ✓ | 1.00 | 1.00 | 1.00 | ✓ |
| q10 | hon-nhan | ✓ | 1.00 | 1.00 | 1.00 | ✓ |
| q11 | can-cuoc | ✓ | 1.00 | 1.00 | 1.00 | ✓ |
| q12 | can-cuoc | ✓ | 1.00 | 1.00 | 1.00 | ✓ |
| q13 | can-cuoc | ✓ | 1.00 | 1.00 | 1.00 | ✓ |
| q14 | dat-dai | ✓ | 1.00 | 1.00 | 1.00 | ✓ |
| q15 | dat-dai | ✓ | 1.00 | 1.00 | 1.00 | ✓ |
| q16 | dat-dai | ✓ | 1.00 | 1.00 | 1.00 | ✓ |
| q17 | nha-o | ✓ | 1.00 | 1.00 | 1.00 | ✓ |
| q18 | nha-o | ✓ | 1.00 | 1.00 | 1.00 | ✓ |
| q19 | nha-o | ✓ | 1.00 | 1.00 | 1.00 | ✓ |
| q20 | bhxh | ✓ | 1.00 | 1.00 | 1.00 | ✓ |
| q21 | bhxh | ✓ | 1.00 | 1.00 | 1.00 | ✓ |
| q22 | bhxh | ✓ | 1.00 | 1.00 | 1.00 | ✓ |
| q23 | doanh-nghiep | ✓ | 1.00 | 1.00 | 1.00 | ✓ |
| q24 | doanh-nghiep | ✓ | 1.00 | 1.00 | 1.00 | ✓ |
| q25 | doanh-nghiep | ✗ | 1.00 | 0.33 | 0.00 | ✓ |
| u01 | ngoai-mien | — | 0.00 | 0.00 | 0.00 | ✗ |
| u02 | ngoai-mien | — | 0.00 | 0.00 | 0.00 | ✗ |
| u03 | ngoai-mien | — | 0.00 | 0.00 | 0.00 | ✗ |
| u04 | ngoai-mien | — | 0.00 | 0.00 | 0.00 | ✗ |
| u05 | ngoai-mien | — | 0.00 | 0.00 | 0.00 | ✗ |
