# Kết quả đánh giá Legal-RAG

- Số câu hỏi: **14** (11 trả lời được, 3 ngoài miền)
- Chỉ mục: top-k = **10**

## Cấu hình chạy

| Mục | Giá trị |
|---|---|
| Thời điểm chạy (UTC) | `2026-12-06T13:39:36+00:00` |
| Git commit | `29224ae8536c7a6df95521e3dc67e47279da2fa0` |
| Trạng thái git | `clean` |
| Bộ câu hỏi | `data/eval/demo_questions.jsonl` |
| sha256 bộ câu hỏi | `22a343f65765c1db` |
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
| MRR@10 | 0.8084 |
| nDCG@10 | 0.8664 |
| Hit@1 | 0.7273 |

## Trích dẫn và câu trả lời

| Thước đo | Giá trị |
|---|---:|
| Citation precision | 0.7727 |
| Citation recall | 0.8182 |
| Citation F1 | 0.7879 |
| Tỷ lệ chứa thông tin vàng | 0.8030 |
| Tỷ lệ chứa đủ thông tin vàng | 0.7273 |
| Tỷ lệ trả lời câu hỏi có đáp án | 0.9091 |
| Tỷ lệ từ chối sai trên câu có đáp án | 0.0909 |
| joint_proxy (proxy, **không** phải đúng tuyệt đối) | 0.6364 |
| joint_strict (đủ Điều vàng + trích dẫn đủ + đủ thông tin) | 0.7273 |

## Khoảng tin cậy 95% (bootstrap 1.000 lần, câu có đáp án)

| Thước đo | Giá trị | CI 95% |
|---|---:|---|
| recall@10 | 1.0000 | [1.0000, 1.0000] |
| mrr@10 | 0.8084 | [0.6071, 1.0000] |
| hit@1 | 0.7273 | [0.4545, 1.0000] |
| citation_f1 | 0.7879 | [0.5455, 1.0000] |
| joint_proxy | 0.6364 | [0.3636, 0.9091] |
| joint_strict | 0.7273 | [0.4545, 1.0000] |

## Theo nhóm câu hỏi

| Nhóm | n | Hit@1 | Citation F1 | joint_strict | Từ chối đúng |
|---|---:|---:|---:|---:|---:|
| ambiguous | 1 | — | — | — | — |
| hard-ood | 1 | — | — | — | 1.00 |
| in-domain-unanswerable | 1 | — | — | — | 1.00 |
| multi-article | 2 | 0.00 | 0.00 | 0.00 | — |
| no-diacritics | 1 | 1.00 | 0.67 | 1.00 | — |
| single | 8 | 0.88 | 1.00 | 0.88 | — |

## Từ chối và độ trễ

| Thước đo | Giá trị |
|---|---:|
| Tỷ lệ trả lời câu hỏi có đáp án | 0.9091 |
| Độ chính xác từ chối (câu phải từ chối, không gồm câu mơ hồ) | 1.0000 |
| Số câu ngoài miền từ chối đúng | 2 |
| Câu vẫn trả lời dù `evidence_sufficient = false` (tính là trả lời) | 0 |
| Độ trễ trung bình (ms) | 9011.2 |
| Độ trễ p50 / p95 (ms) | 8171.6 / 11572.1 |
| Độ trễ truy hồi trung bình / p50 / p95 (ms) | 162.2 / 144.2 / 170.9 |
| Độ trễ sinh câu trả lời trung bình / p50 / p95 (ms) | 8849.0 / 7778.7 / 11408.2 |

## Chế độ sinh câu trả lời

| Thước đo | Giá trị |
|---|---|
| Số câu theo chế độ | extractive: 4, llm:qwen2.5:14b: 10 |
| Số câu LLM thực sự trả lời | 10 |
| Số câu LLM lỗi → fallback extractive | 4 |
| Lỗi LLM theo loại | ClaimGuardRejected: 4 |
| Thời gian LLM trung bình / p95 (ms, gồm thử lại) | 8847.3 / 11406.4 |

## Theo hành vi mong đợi (báo cáo riêng, không gộp)

| Hành vi mong đợi | n | Đúng | Tỷ lệ |
|---|---:|---:|---:|
| Trả lời đúng (có căn cứ + chứa đủ thông tin vàng) | 11 | 8 | 0.7273 |
| Từ chối đúng | 2 | 2 | 1.0000 |
| Không khẳng định khi câu hỏi mơ hồ (hỏi lại hoặc từ chối) | 1 | 0 | 0.0000 |

## Kiểm chứng claim của LLM (#5)

| Thước đo | Giá trị |
|---|---|
| Số câu có đầu ra LLM | 14 |
| citation_faithfulness (marker hợp lệ / tổng marker) | 0.7857 |
| claim_support (claim có căn cứ / claim có citation) | 0.5000 |
| Trạng thái guard | fallback: 4, passed: 7, refusal: 3 |

## Chi tiết theo câu hỏi

| ID | Loại | Đúng Điều@1 | Recall@10 | MRR | Trích dẫn P | Đủ tin cậy | Hành vi (mong đợi → thực tế) |
|---|---|:---:|---:|---:|---:|:---:|---|
| d01 | single | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| d02 | single | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| d03 | single | ✗ | 1.00 | 0.50 | 1.00 | ✓ | answer → answer |
| d04 | single | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| d05 | single | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| d06 | single | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| d07 | single | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| d08 | single | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| d09 | multi-article | ✗ | 1.00 | 0.25 | 0.00 | ✓ | answer → answer |
| d10 | multi-article | ✗ | 1.00 | 0.14 | 0.00 | ✗ | answer → refuse |
| d11 | hard-ood | — | 0.00 | 0.00 | 0.00 | ✗ | refuse → refuse |
| d12 | in-domain-unanswerable | — | 0.00 | 0.00 | 0.00 | ✗ | refuse → refuse |
| d13 | no-diacritics | ✓ | 1.00 | 1.00 | 0.50 | ✓ | answer → answer |
| d14 | ambiguous | — | 0.00 | 0.00 | 0.00 | ✓ | clarify → answer |
