# Kết quả đánh giá Legal-RAG

- Số câu hỏi: **10** (0 trả lời được, 10 ngoài miền)
- Chỉ mục: top-k = **10**
- **Không có câu trả lời được**: các thước đo truy hồi, trích dẫn, joint và CI bên dưới là N/A (ghi 0 chỉ vì không có mẫu).

## Cấu hình chạy

| Mục | Giá trị |
|---|---|
| Thời điểm chạy (UTC) | `2026-12-06T13:37:08+00:00` |
| Git commit | `29224ae8536c7a6df95521e3dc67e47279da2fa0` |
| Trạng thái git | `clean` |
| Bộ câu hỏi | `data/eval/ambiguous.jsonl` |
| sha256 bộ câu hỏi | `82b3c8dc8ecfb57a` |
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
| Recall@10 | 0.0000 |
| Full recall@10 | 0.0000 |
| MRR@10 | 0.0000 |
| nDCG@10 | 0.0000 |
| Hit@1 | 0.0000 |

## Trích dẫn và câu trả lời

| Thước đo | Giá trị |
|---|---:|
| Citation precision | 0.0000 |
| Citation recall | 0.0000 |
| Citation F1 | 0.0000 |
| Tỷ lệ chứa thông tin vàng | 0.0000 |
| Tỷ lệ chứa đủ thông tin vàng | 0.0000 |
| Tỷ lệ trả lời câu hỏi có đáp án | 0.0000 |
| Tỷ lệ từ chối sai trên câu có đáp án | 0.0000 |
| joint_proxy (proxy, **không** phải đúng tuyệt đối) | 0.0000 |
| joint_strict (đủ Điều vàng + trích dẫn đủ + đủ thông tin) | 0.0000 |

## Khoảng tin cậy 95% (bootstrap 1.000 lần, câu có đáp án)

| Thước đo | Giá trị | CI 95% |
|---|---:|---|
| recall@10 | 0.0000 | [0.0000, 0.0000] |
| mrr@10 | 0.0000 | [0.0000, 0.0000] |
| hit@1 | 0.0000 | [0.0000, 0.0000] |
| citation_f1 | 0.0000 | [0.0000, 0.0000] |
| joint_proxy | 0.0000 | [0.0000, 0.0000] |
| joint_strict | 0.0000 | [0.0000, 0.0000] |

## Theo nhóm câu hỏi

| Nhóm | n | Hit@1 | Citation F1 | joint_strict | Từ chối đúng |
|---|---:|---:|---:|---:|---:|
| mo-ho | 10 | — | — | — | — |

## Từ chối và độ trễ

| Thước đo | Giá trị |
|---|---:|
| Tỷ lệ trả lời câu hỏi có đáp án | 0.0000 |
| Độ chính xác từ chối (câu phải từ chối, không gồm câu mơ hồ) | 0.0000 |
| Số câu ngoài miền từ chối đúng | 0 |
| Câu vẫn trả lời dù `evidence_sufficient = false` (tính là trả lời) | 1 |
| Độ trễ trung bình (ms) | 19868.6 |
| Độ trễ p50 / p95 (ms) | 13297.1 / 41862.4 |
| Độ trễ truy hồi trung bình / p50 / p95 (ms) | 117.7 / 111.2 / 161.3 |
| Độ trễ sinh câu trả lời trung bình / p50 / p95 (ms) | 19750.9 / 13187.8 / 41701.1 |

## Chế độ sinh câu trả lời

| Thước đo | Giá trị |
|---|---|
| Số câu theo chế độ | extractive: 2, llm:qwen2.5:14b: 8 |
| Số câu LLM thực sự trả lời | 8 |
| Số câu LLM lỗi → fallback extractive | 2 |
| Lỗi LLM theo loại | ClaimGuardRejected: 2 |
| Thời gian LLM trung bình / p95 (ms, gồm thử lại) | 19748.7 / 41699.3 |

## Theo hành vi mong đợi (báo cáo riêng, không gộp)

| Hành vi mong đợi | n | Đúng | Tỷ lệ |
|---|---:|---:|---:|
| Không khẳng định khi câu hỏi mơ hồ (hỏi lại hoặc từ chối) | 10 | 2 | 0.2000 |

## Kiểm chứng claim của LLM (#5)

| Thước đo | Giá trị |
|---|---|
| Số câu có đầu ra LLM | 10 |
| citation_faithfulness (marker hợp lệ / tổng marker) | 0.8000 |
| claim_support (claim có căn cứ / claim có citation) | 0.6500 |
| Trạng thái guard | fallback: 2, filtered: 1, passed: 5, refusal: 2 |

## Chi tiết theo câu hỏi

| ID | Loại | Đúng Điều@1 | Recall@10 | MRR | Trích dẫn P | Đủ tin cậy | Hành vi (mong đợi → thực tế) |
|---|---|:---:|---:|---:|---:|:---:|---|
| a01 | mo-ho | — | 0.00 | 0.00 | 0.00 | ✓ | clarify → answer |
| a02 | mo-ho | — | 0.00 | 0.00 | 0.00 | ✓ | clarify → answer |
| a03 | mo-ho | — | 0.00 | 0.00 | 0.00 | ✗ | clarify → refuse |
| a04 | mo-ho | — | 0.00 | 0.00 | 0.00 | ✓ | clarify → answer |
| a05 | mo-ho | — | 0.00 | 0.00 | 0.00 | ✓ | clarify → answer |
| a06 | mo-ho | — | 0.00 | 0.00 | 0.00 | ✓ | clarify → answer |
| a07 | mo-ho | — | 0.00 | 0.00 | 0.00 | ✗ | clarify → answer |
| a08 | mo-ho | — | 0.00 | 0.00 | 0.00 | ✗ | clarify → refuse |
| a09 | mo-ho | — | 0.00 | 0.00 | 0.00 | ✓ | clarify → answer |
| a10 | mo-ho | — | 0.00 | 0.00 | 0.00 | ✓ | clarify → answer |
