# Kết quả đánh giá Legal-RAG

- Số câu hỏi: **18** (18 trả lời được, 0 ngoài miền)
- Chỉ mục: top-k = **10**

## Cấu hình chạy

| Mục | Giá trị |
|---|---|
| Thời điểm chạy (UTC) | `2026-12-06T13:33:03+00:00` |
| Git commit | `29224ae8536c7a6df95521e3dc67e47279da2fa0` |
| Trạng thái git | `clean` |
| Bộ câu hỏi | `data/eval/robustness.jsonl` |
| sha256 bộ câu hỏi | `3fa08b19f60a54a7` |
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
| Recall@10 | 0.9444 |
| Full recall@10 | 0.9167 |
| MRR@10 | 0.8796 |
| nDCG@10 | 0.8781 |
| Hit@1 | 0.8333 |

## Trích dẫn và câu trả lời

| Thước đo | Giá trị |
|---|---:|
| Citation precision | 0.7500 |
| Citation recall | 0.7222 |
| Citation F1 | 0.7315 |
| Tỷ lệ chứa thông tin vàng | 0.6389 |
| Tỷ lệ chứa đủ thông tin vàng | 0.6111 |
| Tỷ lệ trả lời câu hỏi có đáp án | 0.8889 |
| Tỷ lệ từ chối sai trên câu có đáp án | 0.1111 |
| joint_proxy (proxy, **không** phải đúng tuyệt đối) | 0.5556 |
| joint_strict (đủ Điều vàng + trích dẫn đủ + đủ thông tin) | 0.5000 |

## Khoảng tin cậy 95% (bootstrap 1.000 lần, câu có đáp án)

| Thước đo | Giá trị | CI 95% |
|---|---:|---|
| recall@10 | 0.9444 | [0.8333, 1.0000] |
| mrr@10 | 0.8796 | [0.7315, 1.0000] |
| hit@1 | 0.8333 | [0.6667, 1.0000] |
| citation_f1 | 0.7315 | [0.5278, 0.9167] |
| joint_proxy | 0.5556 | [0.3333, 0.7778] |
| joint_strict | 0.5000 | [0.2778, 0.7222] |

## Theo nhóm câu hỏi

| Nhóm | n | Hit@1 | Citation F1 | joint_strict | Từ chối đúng |
|---|---:|---:|---:|---:|---:|
| hai-dieu | 3 | 0.67 | 0.39 | 0.00 | — |
| khong-dau | 7 | 1.00 | 1.00 | 0.57 | — |
| telex | 1 | 1.00 | 0.00 | 0.00 | — |
| tu-nhien | 4 | 0.50 | 0.50 | 0.50 | — |
| viet-tat | 3 | 1.00 | 1.00 | 1.00 | — |

## Từ chối và độ trễ

| Thước đo | Giá trị |
|---|---:|
| Tỷ lệ trả lời câu hỏi có đáp án | 0.8889 |
| Độ chính xác từ chối (câu phải từ chối, không gồm câu mơ hồ) | 0.0000 |
| Số câu ngoài miền từ chối đúng | 0 |
| Câu vẫn trả lời dù `evidence_sufficient = false` (tính là trả lời) | 0 |
| Độ trễ trung bình (ms) | 8137.5 |
| Độ trễ p50 / p95 (ms) | 7421.8 / 14386.9 |
| Độ trễ truy hồi trung bình / p50 / p95 (ms) | 136.8 / 131.9 / 162.7 |
| Độ trễ sinh câu trả lời trung bình / p50 / p95 (ms) | 8000.7 / 7289.9 / 14250.4 |

## Chế độ sinh câu trả lời

| Thước đo | Giá trị |
|---|---|
| Số câu theo chế độ | extractive: 1, llm:qwen2.5:14b: 17 |
| Số câu LLM thực sự trả lời | 17 |
| Số câu LLM lỗi → fallback extractive | 1 |
| Lỗi LLM theo loại | ClaimGuardRejected: 1 |
| Thời gian LLM trung bình / p95 (ms, gồm thử lại) | 7999.4 / 14248.7 |

## Theo hành vi mong đợi (báo cáo riêng, không gộp)

| Hành vi mong đợi | n | Đúng | Tỷ lệ |
|---|---:|---:|---:|
| Trả lời đúng (có căn cứ + chứa đủ thông tin vàng) | 18 | 11 | 0.6111 |

## Kiểm chứng claim của LLM (#5)

| Thước đo | Giá trị |
|---|---|
| Số câu có đầu ra LLM | 18 |
| citation_faithfulness (marker hợp lệ / tổng marker) | 1.0000 |
| claim_support (claim có căn cứ / claim có citation) | 0.8426 |
| Trạng thái guard | fallback: 1, filtered: 5, passed: 12 |

## Chi tiết theo câu hỏi

| ID | Loại | Đúng Điều@1 | Recall@10 | MRR | Trích dẫn P | Đủ tin cậy | Hành vi (mong đợi → thực tế) |
|---|---|:---:|---:|---:|---:|:---:|---|
| r01 | khong-dau | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| r02 | khong-dau | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| r03 | viet-tat | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| r04 | viet-tat | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| r05 | khong-dau | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| r06 | tu-nhien | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| r07 | hai-dieu | ✓ | 1.00 | 1.00 | 0.00 | ✗ | answer → refuse |
| r08 | hai-dieu | ✗ | 1.00 | 0.50 | 0.50 | ✓ | answer → answer |
| r09 | khong-dau | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| r10 | tu-nhien | ✗ | 1.00 | 0.33 | 0.00 | ✓ | answer → answer |
| r11 | khong-dau | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| r12 | tu-nhien | ✗ | 0.00 | 0.00 | 0.00 | ✓ | answer → answer |
| r13 | viet-tat | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| r14 | khong-dau | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| r15 | telex | ✓ | 1.00 | 1.00 | 0.00 | ✗ | answer → refuse |
| r16 | hai-dieu | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| r17 | khong-dau | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| r18 | tu-nhien | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
