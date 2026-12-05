# Ablation truy hồi — W1-A2

- Sinh lúc: 2026-12-01T16:13:00+00:00
- Bộ câu hỏi: `data/eval/questions.jsonl` (30 câu; 25 trả lời được, 5 ngoài miền)
- Chỉ mục: 3,281 chunk, 7 văn bản, embedder `st-sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- `k = 10`, warmup = 3 câu mỗi cấu hình (không tính điểm)
- Cùng một chỉ mục, cùng bộ câu hỏi và cùng tham số fusion cho mọi cấu hình.

## Thước đo

- `joint_proxy` = `hit@1` **và** `citation_precision >= 0.5` **và** `contains_all`.
- `joint_strict` = `full_recall@k == 1.0` **và** `citation_recall` đã khử trùng >= 0.5 (câu một Điều) hoặc >= 1.0 (câu nhiều Điều) **và** `contains_all`.
- Chưa có `claim_support` (C5) nên `joint_strict` chưa bao gồm claim-level; khi C2/C5 xong phải chạy lại để khớp số với C6.
- `p50`/`p95` là độ trễ end-to-end của chế độ extractive (truy hồi + trích câu).

## Kết quả

| Cấu hình | R@10 | FullR@10 | MRR@10 | Hit@1 | nDCG@10 | joint_proxy | joint_strict | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 + none | 0.960 | 0.960 | 0.818 | 0.760 | 0.853 | 0.000 | 0.000 | 16 | 33 |
| BM25 + heuristic | 0.960 | 0.960 | 0.933 | 0.920 | 0.940 | 0.800 | 0.720 | 50 | 68 |
| Dense + heuristic | 0.960 | 0.960 | 0.887 | 0.840 | 0.905 | 0.440 | 0.440 | 62 | 69 |
| Hybrid + heuristic | 0.960 | 0.960 | 0.933 | 0.920 | 0.940 | 0.880 | 0.800 | 79 | 100 |
| Hybrid + heuristic + article-level | 1.000 | 1.000 | 0.973 | 0.960 | 0.980 | 0.880 | 0.840 | 79 | 102 |
| Hybrid + heuristic + expand_parent | 1.000 | 1.000 | 0.938 | 0.920 | 0.952 | 0.920 | 0.840 | 78 | 111 |
| Hybrid + heuristic + article-level + expand_parent (mặc định demo) | 1.000 | 1.000 | 0.973 | 0.960 | 0.980 | 0.960 | 0.880 | 79 | 103 |

## Nhận xét

- **BM25 + none** so với Hybrid + heuristic: nDCG -0.087, MRR -0.115, Hit@1 -0.160, FullR +0.000 → giảm.
- **BM25 + heuristic** so với Hybrid + heuristic: nDCG +0.000, MRR +0.000, Hit@1 +0.000, FullR +0.000 → không đổi.
- **Dense + heuristic** so với Hybrid + heuristic: nDCG -0.035, MRR -0.047, Hit@1 -0.080, FullR +0.000 → giảm.
- **Hybrid + heuristic + article-level** so với Hybrid + heuristic: nDCG +0.040, MRR +0.040, Hit@1 +0.040, FullR +0.040 → tăng.
- **Hybrid + heuristic + expand_parent** so với Hybrid + heuristic: nDCG +0.012, MRR +0.004, Hit@1 +0.000, FullR +0.040 → tăng.
- **Hybrid + heuristic + article-level + expand_parent (mặc định demo)** so với Hybrid + heuristic: nDCG +0.040, MRR +0.040, Hit@1 +0.040, FullR +0.040 → tăng.

## Cấu hình chọn

**Hybrid + heuristic + article-level + expand_parent (mặc định demo)** — chọn theo quy tắc `joint_strict → joint_proxy → nDCG@10 → MRR@10 → Hit@1`.

- joint_strict = 0.880, joint_proxy = 0.960, nDCG@10 = 0.980, Hit@1 = 0.960.
- p50/p95 = 79 / 103 ms.

## Rủi ro overfit và giới hạn

- Bộ dev chỉ có 25 câu trả lời được; chênh lệch dưới ~0,04 có thể là nhiễu. Không tune trên tập test/OOD.
- Một số câu nêu số Điều (ví dụ q20) đi qua `lookup_article()` trực tiếp nên không phụ thuộc cấu hình truy hồi; mọi cấu hình cho cùng kết quả ở các câu đó.
- Kết luận chỉ dừng ở mức proxy: chưa có claim-level citation guard (C5) và chưa có C2 nên citation recall được tính lại trong script.

> **Đính chính (05/12/2026):** gạch đầu dòng q20 phía trên **sai**. q20 hỏi
> thời gian đóng BHXH để hưởng lương hưu và **không nêu số Điều**, nên không
> đi qua `lookup_article()`. Trong artifact lịch sử, q20 phụ thuộc cấu hình:
> Hybrid + heuristic có Hit@1/Recall/joint_strict = 0; thêm article-level đạt
> cả ba = 1; chỉ `expand_parent` có Recall=1 nhưng Hit@1=0, MRR=1/9; kết hợp
> hai cờ đạt cả ba = 1. Số liệu và provenance của run lịch sử `d855c56` được
> giữ nguyên; báo cáo mới (nếu có) nằm trong `data/eval/ablation_runs/`.
- Muốn tái lập: `python scripts/run_ablation.py`.
