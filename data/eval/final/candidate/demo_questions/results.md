# Kết quả đánh giá Legal-RAG

- Số câu hỏi: **14** (11 trả lời được, 3 ngoài miền)
- Chỉ mục: top-k = **10**

## Cấu hình chạy

| Mục | Giá trị |
|---|---|
| Thời điểm chạy (UTC) | `2026-12-06T13:21:30+00:00` |
| Git commit | `29224ae8536c7a6df95521e3dc67e47279da2fa0` |
| Trạng thái git | `clean` |
| Bộ câu hỏi | `data/eval/demo_questions.jsonl` |
| sha256 bộ câu hỏi | `22a343f65765c1db` |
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
| MRR@10 | 0.8939 |
| nDCG@10 | 0.9131 |
| Hit@1 | 0.8182 |

## Trích dẫn và câu trả lời

| Thước đo | Giá trị |
|---|---:|
| Citation precision | 0.7273 |
| Citation recall | 0.6818 |
| Citation F1 | 0.6970 |
| Tỷ lệ chứa thông tin vàng | 0.6970 |
| Tỷ lệ chứa đủ thông tin vàng | 0.6364 |
| Tỷ lệ trả lời câu hỏi có đáp án | 0.9091 |
| Tỷ lệ từ chối sai trên câu có đáp án | 0.0909 |
| joint_proxy (proxy, **không** phải đúng tuyệt đối) | 0.6364 |
| joint_strict (đủ Điều vàng + trích dẫn đủ + đủ thông tin) | 0.6364 |

## Khoảng tin cậy 95% (bootstrap 1.000 lần, câu có đáp án)

| Thước đo | Giá trị | CI 95% |
|---|---:|---|
| recall@10 | 1.0000 | [1.0000, 1.0000] |
| mrr@10 | 0.8939 | [0.7273, 1.0000] |
| hit@1 | 0.8182 | [0.5455, 1.0000] |
| citation_f1 | 0.6970 | [0.4242, 0.9394] |
| joint_proxy | 0.6364 | [0.3636, 0.9091] |
| joint_strict | 0.6364 | [0.3636, 0.9091] |

## Theo nhóm câu hỏi

| Nhóm | n | Hit@1 | Citation F1 | joint_strict | Từ chối đúng |
|---|---:|---:|---:|---:|---:|
| ambiguous | 1 | — | — | — | — |
| hard-ood | 1 | — | — | — | 1.00 |
| in-domain-unanswerable | 1 | — | — | — | 0.00 |
| multi-article | 2 | 0.50 | 0.33 | 0.00 | — |
| no-diacritics | 1 | 1.00 | 1.00 | 1.00 | — |
| single | 8 | 0.88 | 0.75 | 0.75 | — |

## Từ chối và độ trễ

| Thước đo | Giá trị |
|---|---:|
| Tỷ lệ trả lời câu hỏi có đáp án | 0.9091 |
| Độ chính xác từ chối (câu phải từ chối, không gồm câu mơ hồ) | 0.5000 |
| Số câu ngoài miền từ chối đúng | 1 |
| Câu vẫn trả lời dù `evidence_sufficient = false` (tính là trả lời) | 0 |
| Độ trễ trung bình (ms) | 159.0 |
| Độ trễ p50 / p95 (ms) | 151.4 / 182.0 |
| Độ trễ truy hồi trung bình / p50 / p95 (ms) | 154.3 / 149.4 / 175.5 |
| Độ trễ sinh câu trả lời trung bình / p50 / p95 (ms) | 4.7 / 3.2 / 8.5 |

## Chế độ sinh câu trả lời

| Thước đo | Giá trị |
|---|---|
| Số câu theo chế độ | extractive: 14 |
| Số câu LLM thực sự trả lời | 0 |
| Số câu LLM lỗi → fallback extractive | 0 |
| Lỗi LLM theo loại | không có |

## Theo hành vi mong đợi (báo cáo riêng, không gộp)

| Hành vi mong đợi | n | Đúng | Tỷ lệ |
|---|---:|---:|---:|
| Trả lời đúng (có căn cứ + chứa đủ thông tin vàng) | 11 | 7 | 0.6364 |
| Từ chối đúng | 2 | 1 | 0.5000 |
| Không khẳng định khi câu hỏi mơ hồ (hỏi lại hoặc từ chối) | 1 | 0 | 0.0000 |

## Chi tiết theo câu hỏi

| ID | Loại | Đúng Điều@1 | Recall@10 | MRR | Trích dẫn P | Đủ tin cậy | Hành vi (mong đợi → thực tế) |
|---|---|:---:|---:|---:|---:|:---:|---|
| d01 | single | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| d02 | single | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| d03 | single | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| d04 | single | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| d05 | single | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| d06 | single | ✓ | 1.00 | 1.00 | 0.00 | ✗ | answer → refuse |
| d07 | single | ✗ | 1.00 | 0.33 | 0.00 | ✓ | answer → answer |
| d08 | single | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| d09 | multi-article | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| d10 | multi-article | ✗ | 1.00 | 0.50 | 0.00 | ✓ | answer → answer |
| d11 | hard-ood | — | 0.00 | 0.00 | 0.00 | ✗ | refuse → refuse |
| d12 | in-domain-unanswerable | — | 0.00 | 0.00 | 0.00 | ✓ | refuse → answer |
| d13 | no-diacritics | ✓ | 1.00 | 1.00 | 1.00 | ✓ | answer → answer |
| d14 | ambiguous | — | 0.00 | 0.00 | 0.00 | ✓ | clarify → answer |
