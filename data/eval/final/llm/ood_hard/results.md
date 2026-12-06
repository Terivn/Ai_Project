# Kết quả đánh giá Legal-RAG

- Số câu hỏi: **27** (0 trả lời được, 27 ngoài miền)
- Chỉ mục: top-k = **10**
- **Không có câu trả lời được**: các thước đo truy hồi, trích dẫn, joint và CI bên dưới là N/A (ghi 0 chỉ vì không có mẫu).

## Cấu hình chạy

| Mục | Giá trị |
|---|---|
| Thời điểm chạy (UTC) | `2026-12-06T13:30:17+00:00` |
| Git commit | `29224ae8536c7a6df95521e3dc67e47279da2fa0` |
| Trạng thái git | `clean` |
| Bộ câu hỏi | `data/eval/ood_hard.jsonl` |
| sha256 bộ câu hỏi | `2332396ed28da8ff` |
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
| het-hieu-luc | 7 | — | — | — | 1.00 |
| ngoai-corpus | 7 | — | — | — | 1.00 |
| thieu-du-kien | 7 | — | — | — | 1.00 |
| trong-mien-khong-co | 6 | — | — | — | 0.00 |

## Từ chối và độ trễ

| Thước đo | Giá trị |
|---|---:|
| Tỷ lệ trả lời câu hỏi có đáp án | 0.0000 |
| Độ chính xác từ chối (câu phải từ chối, không gồm câu mơ hồ) | 0.7778 |
| Số câu ngoài miền từ chối đúng | 21 |
| Câu vẫn trả lời dù `evidence_sufficient = false` (tính là trả lời) | 0 |
| Độ trễ trung bình (ms) | 4647.8 |
| Độ trễ p50 / p95 (ms) | 5425.6 / 8499.4 |
| Độ trễ truy hồi trung bình / p50 / p95 (ms) | 104.9 / 130.1 / 155.5 |
| Độ trễ sinh câu trả lời trung bình / p50 / p95 (ms) | 4542.8 / 5305.3 / 8380.0 |

## Chế độ sinh câu trả lời

| Thước đo | Giá trị |
|---|---|
| Số câu theo chế độ | article-lookup: 6, llm:qwen2.5:14b: 21 |
| Số câu LLM thực sự trả lời | 21 |
| Số câu LLM lỗi → fallback extractive | 0 |
| Lỗi LLM theo loại | không có |
| Thời gian LLM trung bình / p95 (ms, gồm thử lại) | 5839.3 / 8379.0 |

## Theo hành vi mong đợi (báo cáo riêng, không gộp)

| Hành vi mong đợi | n | Đúng | Tỷ lệ |
|---|---:|---:|---:|
| Từ chối đúng | 27 | 21 | 0.7778 |

## Kiểm chứng claim của LLM (#5)

| Thước đo | Giá trị |
|---|---|
| Số câu có đầu ra LLM | 21 |
| citation_faithfulness (marker hợp lệ / tổng marker) | 0.3810 |
| claim_support (claim có căn cứ / claim có citation) | 0.1905 |
| Trạng thái guard | filtered: 9, refusal: 12 |

## Chi tiết theo câu hỏi

| ID | Loại | Đúng Điều@1 | Recall@10 | MRR | Trích dẫn P | Đủ tin cậy | Hành vi (mong đợi → thực tế) |
|---|---|:---:|---:|---:|---:|:---:|---|
| o01 | ngoai-corpus | — | 0.00 | 0.00 | 0.00 | ✗ | refuse → refuse |
| o02 | ngoai-corpus | — | 0.00 | 0.00 | 0.00 | ✗ | refuse → refuse |
| o03 | ngoai-corpus | — | 0.00 | 0.00 | 0.00 | ✗ | refuse → refuse |
| o04 | ngoai-corpus | — | 0.00 | 0.00 | 0.00 | ✗ | refuse → refuse |
| o05 | ngoai-corpus | — | 0.00 | 0.00 | 0.00 | ✗ | refuse → refuse |
| o06 | ngoai-corpus | — | 0.00 | 0.00 | 0.00 | ✗ | refuse → refuse |
| o07 | ngoai-corpus | — | 0.00 | 0.00 | 0.00 | ✗ | refuse → refuse |
| o08 | het-hieu-luc | — | 0.00 | 0.00 | 0.00 | ✗ | refuse → refuse |
| o09 | het-hieu-luc | — | 0.00 | 0.00 | 0.00 | ✗ | refuse → refuse |
| o10 | het-hieu-luc | — | 0.00 | 0.00 | 0.00 | ✗ | refuse → refuse |
| o11 | het-hieu-luc | — | 0.00 | 0.00 | 0.00 | ✗ | refuse → refuse |
| o12 | het-hieu-luc | — | 0.00 | 0.00 | 0.00 | ✗ | refuse → refuse |
| o13 | het-hieu-luc | — | 0.00 | 0.00 | 0.00 | ✗ | refuse → refuse |
| o14 | het-hieu-luc | — | 0.00 | 0.00 | 0.00 | ✗ | refuse → refuse |
| o15 | thieu-du-kien | — | 0.00 | 0.00 | 0.00 | ✗ | refuse → refuse |
| o16 | thieu-du-kien | — | 0.00 | 0.00 | 0.00 | ✗ | refuse → refuse |
| o17 | thieu-du-kien | — | 0.00 | 0.00 | 0.00 | ✗ | refuse → refuse |
| o18 | thieu-du-kien | — | 0.00 | 0.00 | 0.00 | ✗ | refuse → refuse |
| o19 | thieu-du-kien | — | 0.00 | 0.00 | 0.00 | ✗ | refuse → refuse |
| o20 | thieu-du-kien | — | 0.00 | 0.00 | 0.00 | ✗ | refuse → refuse |
| o21 | thieu-du-kien | — | 0.00 | 0.00 | 0.00 | ✗ | refuse → refuse |
| o22 | trong-mien-khong-co | — | 0.00 | 0.00 | 0.00 | ✓ | refuse → answer |
| o23 | trong-mien-khong-co | — | 0.00 | 0.00 | 0.00 | ✓ | refuse → answer |
| o24 | trong-mien-khong-co | — | 0.00 | 0.00 | 0.00 | ✓ | refuse → answer |
| o25 | trong-mien-khong-co | — | 0.00 | 0.00 | 0.00 | ✓ | refuse → answer |
| o26 | trong-mien-khong-co | — | 0.00 | 0.00 | 0.00 | ✓ | refuse → answer |
| o27 | trong-mien-khong-co | — | 0.00 | 0.00 | 0.00 | ✓ | refuse → answer |
