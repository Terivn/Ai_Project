# Ablation truy hồi — W1-A2

- Sinh lúc: 2026-12-05T14:20:05+00:00
- Protocol: **official-dev-ablation**; git `594b6135bfd2a27034cb489572bb33cbca941bfe`
- Bộ câu hỏi: `data/eval/questions.jsonl` (SHA256 `f2dbc8c6cf6c37c8…`; 30 câu; 25 trả lời được, 5 ngoài miền)
- Chỉ mục: 3,281 chunk, 7 văn bản, embedder `st-sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`; manifest SHA256 `61473b7101fda679…`
- `k = 10`, warmup = 3 câu mỗi cấu hình (không tính điểm)
- Cùng một chỉ mục, cùng bộ câu hỏi và cùng tham số fusion cho mọi cấu hình.

## Thước đo

- `joint_proxy` = `hit@1` **và** `citation_precision >= 0.5` **và** `contains_all`.
- `joint_strict` = `full_recall@k == 1.0` **và** `citation_recall` đã khử trùng >= 0.5 (câu một Điều) hoặc >= 1.0 (câu nhiều Điều) **và** `contains_all`.
- Chưa có `claim_support` (C5) nên `joint_strict` chưa bao gồm claim-level; khi C2/C5 xong phải chạy lại để khớp số với C6.
- `p50`/`p95` là độ trễ end-to-end của chế độ extractive (truy hồi + trích câu).
- `Ans%` = tỷ lệ câu có đáp án được trả lời (evidence_sufficient); `FalseRef%` = tỷ lệ câu có đáp án bị từ chối sai. `UArt@10` = số Điều khác nhau trung bình trong ngân sách 10 phần tử truy hồi.

## Kết quả

| Cấu hình | R@10 | FullR@10 | MRR@10 | Hit@1 | nDCG@10 | joint_proxy | joint_strict | Ans% | FalseRef% | UArt@10 | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 + none | 0.960 | 0.960 | 0.818 | 0.760 | 0.853 | 0.000 | 0.000 | 0.000 | 1.000 | 6.7 | 14 | 29 |
| BM25 + heuristic | 0.960 | 0.960 | 0.933 | 0.920 | 0.940 | 0.800 | 0.720 | 1.000 | 0.000 | 6.3 | 39 | 53 |
| Dense + heuristic | 0.960 | 0.960 | 0.887 | 0.840 | 0.905 | 0.440 | 0.440 | 0.520 | 0.480 | 6.1 | 58 | 75 |
| Hybrid + heuristic | 0.960 | 0.960 | 0.933 | 0.920 | 0.940 | 0.880 | 0.800 | 1.000 | 0.000 | 6.2 | 71 | 92 |
| Hybrid + heuristic + article-level | 1.000 | 1.000 | 0.973 | 0.960 | 0.980 | 0.880 | 0.840 | 1.000 | 0.000 | 10.0 | 71 | 101 |
| Hybrid + heuristic + expand_parent | 1.000 | 1.000 | 0.938 | 0.920 | 0.952 | 0.920 | 0.840 | 1.000 | 0.000 | 10.0 | 76 | 114 |
| Hybrid + heuristic + article-level + expand_parent (mặc định demo) | 1.000 | 1.000 | 0.973 | 0.960 | 0.980 | 0.960 | 0.880 | 1.000 | 0.000 | 10.0 | 76 | 104 |

`Answer_rate`/confidence là kết quả end-to-end dưới **cùng confidence policy**, không phải phép đo đóng góp thuần túy của retriever. Cấu hình `BM25 + none` không có feature heuristic (coverage/phrase/title/bm25) nên confidence thường thấp hơn ngưỡng 0,60; `joint_* = 0` ở cấu hình đó có thể do từ chối, không phải retrieval sai. `refusal_accuracy` trên 5 câu OOD chỉ có nghĩa khi đọc kèm `false_refusal_rate`.

## Nhận xét

- **BM25 + none** so với Hybrid + heuristic: nDCG -0.087, MRR -0.115, Hit@1 -0.160, FullR +0.000 → giảm.
- **BM25 + heuristic** so với Hybrid + heuristic: nDCG +0.000, MRR +0.000, Hit@1 +0.000, FullR +0.000 → không đổi.
- **Dense + heuristic** so với Hybrid + heuristic: nDCG -0.035, MRR -0.047, Hit@1 -0.080, FullR +0.000 → giảm.
- **Hybrid + heuristic + article-level** so với Hybrid + heuristic: nDCG +0.040, MRR +0.040, Hit@1 +0.040, FullR +0.040 → tăng.
- **Hybrid + heuristic + expand_parent** so với Hybrid + heuristic: nDCG +0.012, MRR +0.004, Hit@1 +0.000, FullR +0.040 → tăng.
- **Hybrid + heuristic + article-level + expand_parent (mặc định demo)** so với Hybrid + heuristic: nDCG +0.040, MRR +0.040, Hit@1 +0.040, FullR +0.040 → tăng.

## Khác biệt ghép cặp so với Hybrid + heuristic

| Cấu hình | joint_strict tốt hơn / kém hơn / bằng | joint_proxy tốt hơn / kém hơn / bằng |
|---|---:|---:|
| BM25 + none | 0 / 20 / 5 | 0 / 22 / 3 |
| BM25 + heuristic | 0 / 2 / 23 | 0 / 2 / 23 |
| Dense + heuristic | 0 / 9 / 16 | 0 / 11 / 14 |
| Hybrid + heuristic + article-level | 1 / 0 / 24 | 1 / 1 / 23 |
| Hybrid + heuristic + expand_parent | 1 / 0 / 24 | 1 / 0 / 24 |
| Hybrid + heuristic + article-level + expand_parent (mặc định demo) | 2 / 0 / 23 | 2 / 0 / 23 |

Đây là khác biệt ghép cặp chính xác trên 25 câu dev. Chưa báo CI/bootstrap trong script này để tránh tạo chuẩn thống kê cạnh tranh với C2 (#34); chênh lệch 1–2 câu **không** được coi là ý nghĩa thống kê.

## Cấu hình chọn

**Hybrid + heuristic + article-level + expand_parent (mặc định demo)** — chọn theo quy tắc `joint_strict → joint_proxy → nDCG@10 → MRR@10 → Hit@1`.

- joint_strict = 0.880, joint_proxy = 0.960, nDCG@10 = 0.980, Hit@1 = 0.960.
- p50/p95 = 76 / 104 ms.
- Cấu hình demo (`top_k_final`) = 6; bảng ablation đo ở `k = 10`.
- Trạng thái: **tentative_on_dev** — Chỉ là cấu hình tạm chọn trên dev; chênh lệch 1–2 câu chưa chứng minh ý nghĩa thống kê. Khoá cấu hình trước khi đánh giá held-out.

## Rủi ro overfit và giới hạn

- Bộ dev chỉ có 25 câu trả lời được; chênh lệch dưới ~0,04 có thể là nhiễu. Không tune trên tập test/OOD.
- q20 **không nêu số Điều** và kết quả phụ thuộc cấu hình truy hồi. Chỉ kết luận direct lookup cho câu có `retrieval.direct_hit`/`answer_mode` tương ứng trong trace thực tế; không suy Điều vàng từ dataset.
- Kết luận chỉ dừng ở mức proxy: chưa có claim-level citation guard (C5) và chưa có C2 nên citation recall được tính lại trong script.
- Muốn tái lập: `python scripts/run_ablation.py --out-dir data/eval/ablation_runs/<UTC>` (không ghi đè run cũ).
