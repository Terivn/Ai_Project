# Kết quả đánh giá Legal-RAG

- Số câu hỏi: **18** (18 trả lời được, 0 ngoài miền)
- Chỉ mục: top-k = **10**

## Cấu hình chạy

| Mục | Giá trị |
|---|---|
| Thời điểm chạy (UTC) | `2026-12-06T13:21:26+00:00` |
| Git commit | `29224ae8536c7a6df95521e3dc67e47279da2fa0` |
| Trạng thái git | `clean` |
| Bộ câu hỏi | `data/eval/robustness.jsonl` |
| sha256 bộ câu hỏi | `3fa08b19f60a54a7` |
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
| Full recall@10 | 0.9722 |
| MRR@10 | 0.8565 |
| nDCG@10 | 0.8747 |
| Hit@1 | 0.7778 |

## Trích dẫn và câu trả lời

| Thước đo | Giá trị |
|---|---:|
| Citation precision | 0.5000 |
| Citation recall | 0.4722 |
| Citation F1 | 0.4815 |
| Tỷ lệ chứa thông tin vàng | 0.3611 |
| Tỷ lệ chứa đủ thông tin vàng | 0.3333 |
| Tỷ lệ trả lời câu hỏi có đáp án | 0.5556 |
| Tỷ lệ từ chối sai trên câu có đáp án | 0.4444 |
| joint_proxy (proxy, **không** phải đúng tuyệt đối) | 0.2778 |
| joint_strict (đủ Điều vàng + trích dẫn đủ + đủ thông tin) | 0.2778 |

## Khoảng tin cậy 95% (bootstrap 1.000 lần, câu có đáp án)

| Thước đo | Giá trị | CI 95% |
|---|---:|---|
| recall@10 | 1.0000 | [1.0000, 1.0000] |
| mrr@10 | 0.8565 | [0.7222, 0.9722] |
| hit@1 | 0.7778 | [0.5556, 0.9444] |
| citation_f1 | 0.4815 | [0.2593, 0.7037] |
| joint_proxy | 0.2778 | [0.1111, 0.5000] |
| joint_strict | 0.2778 | [0.1111, 0.5000] |

## Theo nhóm câu hỏi

| Nhóm | n | Hit@1 | Citation F1 | joint_strict | Từ chối đúng |
|---|---:|---:|---:|---:|---:|
| hai-dieu | 3 | 0.67 | 0.22 | 0.00 | — |
| khong-dau | 7 | 1.00 | 1.00 | 0.57 | — |
| telex | 1 | 0.00 | 0.00 | 0.00 | — |
| tu-nhien | 4 | 0.50 | 0.00 | 0.00 | — |
| viet-tat | 3 | 1.00 | 0.33 | 0.33 | — |

## Từ chối và độ trễ

| Thước đo | Giá trị |
|---|---:|
| Tỷ lệ trả lời câu hỏi có đáp án | 0.5556 |
| Độ chính xác từ chối (câu phải từ chối, không gồm câu mơ hồ) | 0.0000 |
| Số câu ngoài miền từ chối đúng | 0 |
| Câu vẫn trả lời dù `evidence_sufficient = false` (tính là trả lời) | 0 |
| Độ trễ trung bình (ms) | 154.8 |
| Độ trễ p50 / p95 (ms) | 147.2 / 180.9 |
| Độ trễ truy hồi trung bình / p50 / p95 (ms) | 150.9 / 145.8 / 171.7 |
| Độ trễ sinh câu trả lời trung bình / p50 / p95 (ms) | 3.9 / 3.0 / 8.0 |

## Chế độ sinh câu trả lời

| Thước đo | Giá trị |
|---|---|
| Số câu theo chế độ | extractive: 18 |
| Số câu LLM thực sự trả lời | 0 |
| Số câu LLM lỗi → fallback extractive | 0 |
| Lỗi LLM theo loại | không có |

## Theo hành vi mong đợi (báo cáo riêng, không gộp)

| Hành vi mong đợi | n | Đúng | Tỷ lệ |
|---|---:|---:|---:|
| Trả lời đúng (có căn cứ + chứa đủ thông tin vàng) | 18 | 6 | 0.3333 |

## Chi tiết theo câu hỏi

| ID | Loại | Đúng Điều@1 | Recall@10 | MRR | Trích dẫn P | Đủ tin cậy | Hành vi (mong đợi → thực tế) |
|---|---|:---:|---:|---:|---:|:---:|---|
| r01 | khong-dau | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| r02 | khong-dau | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| r03 | viet-tat | ✓ | 1.00 | 1.00 | 0.00 | ✗ | answer → refuse |
| r04 | viet-tat | ✓ | 1.00 | 1.00 | 0.00 | ✗ | answer → refuse |
| r05 | khong-dau | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| r06 | tu-nhien | ✓ | 1.00 | 1.00 | 0.00 | ✗ | answer → refuse |
| r07 | hai-dieu | ✓ | 1.00 | 1.00 | 0.00 | ✗ | answer → refuse |
| r08 | hai-dieu | ✗ | 1.00 | 0.33 | 0.00 | ✓ | answer → answer |
| r09 | khong-dau | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| r10 | tu-nhien | ✗ | 1.00 | 0.33 | 0.00 | ✗ | answer → refuse |
| r11 | khong-dau | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| r12 | tu-nhien | ✗ | 1.00 | 0.25 | 0.00 | ✗ | answer → refuse |
| r13 | viet-tat | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| r14 | khong-dau | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| r15 | telex | ✗ | 1.00 | 0.50 | 0.00 | ✗ | answer → refuse |
| r16 | hai-dieu | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| r17 | khong-dau | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| r18 | tu-nhien | ✓ | 1.00 | 1.00 | 0.00 | ✗ | answer → refuse |
