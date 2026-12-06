# Kết quả đánh giá Legal-RAG

- Số câu hỏi: **30** (25 trả lời được, 5 ngoài miền)
- Chỉ mục: top-k = **10**

## Cấu hình chạy

| Mục | Giá trị |
|---|---|
| Thời điểm chạy (UTC) | `2026-12-06T13:21:19+00:00` |
| Git commit | `29224ae8536c7a6df95521e3dc67e47279da2fa0` |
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
| sha256 manifest chỉ mục | `e92db880601a73ec` |
| Số chunk trong chỉ mục | `6981` |

## Truy hồi

| Thước đo | Giá trị |
|---|---:|
| Recall@10 | 1.0000 |
| Full recall@10 | 1.0000 |
| MRR@10 | 0.9413 |
| nDCG@10 | 0.9555 |
| Hit@1 | 0.9200 |

## Trích dẫn và câu trả lời

| Thước đo | Giá trị |
|---|---:|
| Citation precision | 0.8800 |
| Citation recall | 0.8400 |
| Citation F1 | 0.8533 |
| Tỷ lệ chứa thông tin vàng | 0.9200 |
| Tỷ lệ chứa đủ thông tin vàng | 0.9200 |
| Tỷ lệ trả lời câu hỏi có đáp án | 1.0000 |
| Tỷ lệ từ chối sai trên câu có đáp án | 0.0000 |
| joint_proxy (proxy, **không** phải đúng tuyệt đối) | 0.8800 |
| joint_strict (đủ Điều vàng + trích dẫn đủ + đủ thông tin) | 0.8000 |

## Khoảng tin cậy 95% (bootstrap 1.000 lần, câu có đáp án)

| Thước đo | Giá trị | CI 95% |
|---|---:|---|
| recall@10 | 1.0000 | [1.0000, 1.0000] |
| mrr@10 | 0.9413 | [0.8560, 1.0000] |
| hit@1 | 0.9200 | [0.8000, 1.0000] |
| citation_f1 | 0.8533 | [0.7067, 0.9600] |
| joint_proxy | 0.8800 | [0.7200, 1.0000] |
| joint_strict | 0.8000 | [0.6400, 0.9200] |

## Theo nhóm câu hỏi

| Nhóm | n | Hit@1 | Citation F1 | joint_strict | Từ chối đúng |
|---|---:|---:|---:|---:|---:|
| bhxh | 3 | 1.00 | 0.44 | 0.00 | — |
| can-cuoc | 3 | 1.00 | 1.00 | 1.00 | — |
| dat-dai | 3 | 1.00 | 1.00 | 1.00 | — |
| doanh-nghiep | 3 | 0.67 | 0.67 | 0.67 | — |
| hon-nhan | 3 | 0.67 | 0.67 | 0.67 | — |
| lao-dong | 7 | 1.00 | 1.00 | 1.00 | — |
| ngoai-mien | 5 | — | — | — | 1.00 |
| nha-o | 3 | 1.00 | 1.00 | 1.00 | — |

## Từ chối và độ trễ

| Thước đo | Giá trị |
|---|---:|
| Tỷ lệ trả lời câu hỏi có đáp án | 1.0000 |
| Độ chính xác từ chối (câu phải từ chối, không gồm câu mơ hồ) | 1.0000 |
| Số câu ngoài miền từ chối đúng | 5 |
| Câu vẫn trả lời dù `evidence_sufficient = false` (tính là trả lời) | 0 |
| Độ trễ trung bình (ms) | 147.4 |
| Độ trễ p50 / p95 (ms) | 147.7 / 178.6 |
| Độ trễ truy hồi trung bình / p50 / p95 (ms) | 143.4 / 144.6 / 175.2 |
| Độ trễ sinh câu trả lời trung bình / p50 / p95 (ms) | 4.0 / 3.4 / 10.1 |

## Chế độ sinh câu trả lời

| Thước đo | Giá trị |
|---|---|
| Số câu theo chế độ | extractive: 30 |
| Số câu LLM thực sự trả lời | 0 |
| Số câu LLM lỗi → fallback extractive | 0 |
| Lỗi LLM theo loại | không có |

## Theo hành vi mong đợi (báo cáo riêng, không gộp)

| Hành vi mong đợi | n | Đúng | Tỷ lệ |
|---|---:|---:|---:|
| Trả lời đúng (có căn cứ + chứa đủ thông tin vàng) | 25 | 23 | 0.9200 |
| Từ chối đúng | 5 | 5 | 1.0000 |

## Chi tiết theo câu hỏi

| ID | Loại | Đúng Điều@1 | Recall@10 | MRR | Trích dẫn P | Đủ tin cậy | Hành vi (mong đợi → thực tế) |
|---|---|:---:|---:|---:|---:|:---:|---|
| q01 | lao-dong | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| q02 | lao-dong | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| q03 | lao-dong | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| q04 | lao-dong | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| q05 | lao-dong | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| q06 | lao-dong | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| q07 | lao-dong | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| q08 | hon-nhan | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| q09 | hon-nhan | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| q10 | hon-nhan | ✗ | 1.00 | 0.33 | 0.00 | ✓ | answer → answer |
| q11 | can-cuoc | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| q12 | can-cuoc | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| q13 | can-cuoc | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| q14 | dat-dai | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| q15 | dat-dai | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| q16 | dat-dai | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| q17 | nha-o | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| q18 | nha-o | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| q19 | nha-o | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| q20 | bhxh | ✓ | 1.00 | 1.00 | 0.00 | ✓ | answer → answer |
| q21 | bhxh | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| q22 | bhxh | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| q23 | doanh-nghiep | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| q24 | doanh-nghiep | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| q25 | doanh-nghiep | ✗ | 1.00 | 0.20 | 0.00 | ✓ | answer → answer |
| u01 | ngoai-mien | — | 0.00 | 0.00 | 0.00 | ✗ | refuse → refuse |
| u02 | ngoai-mien | — | 0.00 | 0.00 | 0.00 | ✗ | refuse → refuse |
| u03 | ngoai-mien | — | 0.00 | 0.00 | 0.00 | ✗ | refuse → refuse |
| u04 | ngoai-mien | — | 0.00 | 0.00 | 0.00 | ✗ | refuse → refuse |
| u05 | ngoai-mien | — | 0.00 | 0.00 | 0.00 | ✗ | refuse → refuse |
