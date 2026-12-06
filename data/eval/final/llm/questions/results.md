# Kết quả đánh giá Legal-RAG

- Số câu hỏi: **30** (25 trả lời được, 5 ngoài miền)
- Chỉ mục: top-k = **10**

## Cấu hình chạy

| Mục | Giá trị |
|---|---|
| Thời điểm chạy (UTC) | `2026-12-06T13:27:50+00:00` |
| Git commit | `29224ae8536c7a6df95521e3dc67e47279da2fa0` |
| Trạng thái git | `clean` |
| Bộ câu hỏi | `data/eval/questions.jsonl` |
| sha256 bộ câu hỏi | `f2dbc8c6cf6c37c8` |
| Chế độ trả lời (cấu hình) | `llm:qwen2.5:14b` |
| Chế độ trả lời (thực tế) | `mixed` |
| Phương thức truy hồi | `hybrid` |
| Embedder (cấu hình) | `auto` |
| Embedder (chỉ mục đã nạp) | `st-sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| Reranker | `heuristic` |
| LLM provider / model | `ollama / qwen2.5:14b` |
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
| Citation precision | 0.9200 |
| Citation recall | 0.9200 |
| Citation F1 | 0.9067 |
| Tỷ lệ chứa thông tin vàng | 0.9200 |
| Tỷ lệ chứa đủ thông tin vàng | 0.9200 |
| Tỷ lệ trả lời câu hỏi có đáp án | 0.9600 |
| Tỷ lệ từ chối sai trên câu có đáp án | 0.0400 |
| joint_proxy (proxy, **không** phải đúng tuyệt đối) | 0.9200 |
| joint_strict (đủ Điều vàng + trích dẫn đủ + đủ thông tin) | 0.8400 |

## Khoảng tin cậy 95% (bootstrap 1.000 lần, câu có đáp án)

| Thước đo | Giá trị | CI 95% |
|---|---:|---|
| recall@10 | 1.0000 | [1.0000, 1.0000] |
| mrr@10 | 0.9733 | [0.9200, 1.0000] |
| hit@1 | 0.9600 | [0.8800, 1.0000] |
| citation_f1 | 0.9067 | [0.8133, 0.9733] |
| joint_proxy | 0.9200 | [0.8000, 1.0000] |
| joint_strict | 0.8400 | [0.6800, 0.9600] |

## Theo nhóm câu hỏi

| Nhóm | n | Hit@1 | Citation F1 | joint_strict | Từ chối đúng |
|---|---:|---:|---:|---:|---:|
| bhxh | 3 | 1.00 | 0.67 | 0.33 | — |
| can-cuoc | 3 | 1.00 | 1.00 | 1.00 | — |
| dat-dai | 3 | 1.00 | 1.00 | 1.00 | — |
| doanh-nghiep | 3 | 0.67 | 0.67 | 0.33 | — |
| hon-nhan | 3 | 1.00 | 0.89 | 1.00 | — |
| lao-dong | 7 | 1.00 | 1.00 | 1.00 | — |
| ngoai-mien | 5 | — | — | — | 1.00 |
| nha-o | 3 | 1.00 | 1.00 | 1.00 | — |

## Từ chối và độ trễ

| Thước đo | Giá trị |
|---|---:|
| Tỷ lệ trả lời câu hỏi có đáp án | 0.9600 |
| Độ chính xác từ chối (câu phải từ chối, không gồm câu mơ hồ) | 1.0000 |
| Số câu ngoài miền từ chối đúng | 5 |
| Câu vẫn trả lời dù `evidence_sufficient = false` (tính là trả lời) | 0 |
| Độ trễ trung bình (ms) | 11774.3 |
| Độ trễ p50 / p95 (ms) | 6086.7 / 36697.6 |
| Độ trễ truy hồi trung bình / p50 / p95 (ms) | 135.0 / 131.0 / 164.2 |
| Độ trễ sinh câu trả lời trung bình / p50 / p95 (ms) | 11639.3 / 5974.5 / 36537.2 |

## Chế độ sinh câu trả lời

| Thước đo | Giá trị |
|---|---|
| Số câu theo chế độ | extractive: 5, llm:qwen2.5:14b: 25 |
| Số câu LLM thực sự trả lời | 25 |
| Số câu LLM lỗi → fallback extractive | 5 |
| Lỗi LLM theo loại | ClaimGuardRejected: 5 |
| Thời gian LLM trung bình / p95 (ms, gồm thử lại) | 11638.0 / 36535.8 |

## Theo hành vi mong đợi (báo cáo riêng, không gộp)

| Hành vi mong đợi | n | Đúng | Tỷ lệ |
|---|---:|---:|---:|
| Trả lời đúng (có căn cứ + chứa đủ thông tin vàng) | 25 | 23 | 0.9200 |
| Từ chối đúng | 5 | 5 | 1.0000 |

## Kiểm chứng claim của LLM (#5)

| Thước đo | Giá trị |
|---|---|
| Số câu có đầu ra LLM | 30 |
| citation_faithfulness (marker hợp lệ / tổng marker) | 0.8000 |
| claim_support (claim có căn cứ / claim có citation) | 0.6667 |
| Trạng thái guard | fallback: 5, filtered: 2, passed: 19, refusal: 4 |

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
| q10 | hon-nhan | ✓ | 1.00 | 1.00 | 0.50 | ✓ | answer → answer |
| q11 | can-cuoc | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| q12 | can-cuoc | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| q13 | can-cuoc | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| q14 | dat-dai | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| q15 | dat-dai | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| q16 | dat-dai | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| q17 | nha-o | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| q18 | nha-o | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| q19 | nha-o | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| q20 | bhxh | ✓ | 1.00 | 1.00 | 0.50 | ✓ | answer → answer |
| q21 | bhxh | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| q22 | bhxh | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| q23 | doanh-nghiep | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| q24 | doanh-nghiep | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| q25 | doanh-nghiep | ✗ | 1.00 | 0.33 | 0.00 | ✗ | answer → refuse |
| u01 | ngoai-mien | — | 0.00 | 0.00 | 0.00 | ✗ | refuse → refuse |
| u02 | ngoai-mien | — | 0.00 | 0.00 | 0.00 | ✗ | refuse → refuse |
| u03 | ngoai-mien | — | 0.00 | 0.00 | 0.00 | ✗ | refuse → refuse |
| u04 | ngoai-mien | — | 0.00 | 0.00 | 0.00 | ✗ | refuse → refuse |
| u05 | ngoai-mien | — | 0.00 | 0.00 | 0.00 | ✗ | refuse → refuse |
