# Báo cáo đánh giá cuối (W1-C6)

Sinh bởi `python scripts/run_final_eval.py --warmup 3 --out /kaggle/working/ket_qua/final_out --candidate-index /kaggle/working/b2/index --with-llm --gpu-usd-per-hour 0.35 --gpu-label "Google Cloud Compute Engine, NVIDIA T4 on-demand, chỉ phí GPU; cloud.google.com/compute/gpus-pricing, tra 06/12/2026"`; mọi số đọc từ `results.json` của cùng lần chạy (`results.json` cho dev, `final/<bộ>/results.json` cho các bộ khác, `final/compare|candidate|llm/...` cho các so sánh).

> **Chấm lại hành vi (#38 R-01).** Chấm lại hành vi answer/refuse/clarify theo câu trả lời thực tế thay vì evidence_sufficient (review #38 R-01); không chạy lại truy hồi/sinh. Lệnh `python scripts/run_final_eval.py --rescore --candidate-label B2 --candidate-ref-corpus-sha256 fd9fcdcf81d4de7b2ea9898568863287baff7d17bdc3b895b3d09d6afb44f059 --candidate-ref-doc "docs/BASELINE.md (sha256 corpus B2 gốc), docs/experiments/W1-B2-CANDIDATE-INDEX-EVALUATION-2026-12-03.md (kết quả B2 gốc)"` tại commit `71c4c060b337` (git clean), 2026-12-06T15:03:44+00:00. Snapshot dưới đây là của lần chạy gốc (`29224ae`, 2026-12-06T13:20:17+00:00). Câu đổi kết quả hành vi: `final/llm/ambiguous/results.json`: a07.

## Snapshot

| Mục | Giá trị |
|---|---|
| Thời điểm chạy (UTC) | `2026-12-06T13:20:17+00:00` |
| Git commit | `29224ae` |
| Trạng thái git | `clean` |
| sha256 manifest chỉ mục | `8ea5b356f4333b59` |
| Số chunk | `3281` |
| sha256 corpus (`chunks.jsonl`) | `28c9e380a73b12de` |
| Embedder của chỉ mục đã nạp | `st-sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| Dense search | `True` |
| Chế độ trả lời | `extractive` |
| LLM | `không dùng` |
| Warmup | `3` |
| Cấu hình | `method=hybrid, embedder=auto, reranker=heuristic, llm_provider=extractive, min_confidence=0.6, fusion=rrf, top_k_final=6, article_ranking=True, expand_parent=True, allow_soft_filter=True, query_expansion=True` |
| Môi trường | `python=3.13.16, platform=Linux-6.18.55+-x86_64-with-glibc2.39, cpu_count=4, torch=2.11.0+cu130, cuda=True, gpu=Tesla T4` |

## Truy hồi và trích dẫn (câu có đáp án)

| Bộ | n | Recall@10 | MRR@10 | Hit@1 | Citation F1 | joint_proxy | joint_strict |
|---|---:|---:|---:|---:|---:|---:|---:|
| questions | 30 | 1.000 | 0.973 | 0.960 | 0.933 | 0.960 | 0.880 |
| robustness | 18 | 0.944 | 0.880 | 0.833 | 0.630 | 0.389 | 0.389 |
| demo_questions | 14 | 1.000 | 0.808 | 0.727 | 0.758 | 0.727 | 0.818 |

CI 95% (bootstrap, bộ dev): recall@10 [1.000, 1.000]; mrr@10 [0.920, 1.000]; hit@1 [0.880, 1.000]; citation_f1 [0.840, 1.000]; joint_proxy [0.880, 1.000]; joint_strict [0.760, 1.000]

## Hành vi theo từng bộ (answer / refuse / clarify tách riêng)

| Bộ | Hành vi mong đợi | n | Đúng | Tỷ lệ |
|---|---|---:|---:|---:|
| questions | answer | 25 | 24 | 0.960 |
| questions | refuse | 5 | 5 | 1.000 |
| ood_hard | refuse | 27 | 6 | 0.222 |
| robustness | answer | 18 | 8 | 0.444 |
| ambiguous | clarify | 10 | 1 | 0.100 |
| demo_questions | answer | 11 | 9 | 0.818 |
| demo_questions | refuse | 2 | 1 | 0.500 |
| demo_questions | clarify | 1 | 0 | 0.000 |

## Độ trễ và chế độ sinh

| Bộ | p50 / p95 tổng (ms) | p95 truy hồi (ms) | p95 sinh (ms) | LLM dùng | Fallback |
|---|---|---:|---:|---:|---:|
| questions | 162.6 / 193.3 | 184.8 | 9.6 | 0 | 0 |
| ood_hard | 156.3 / 193.4 | 190.0 | 15.5 | 0 | 0 |
| robustness | 157.0 / 188.8 | 181.3 | 12.8 | 0 | 0 |
| ambiguous | 141.0 / 186.2 | 176.4 | 16.5 | 0 | 0 |
| demo_questions | 172.2 / 196.1 | 190.2 | 10.4 | 0 | 0 |

## Phân loại lỗi (50 câu sai trên mọi bộ)

| Loại lỗi | Số câu |
|---|---:|
| refusal sai (trả lời câu phải từ chối) | 22 |
| sai Điều | 6 |
| miss retrieval | 1 |
| citation sai | 5 |
| generation sai | 3 |
| refusal sai (từ chối câu trả lời được) | 3 |
| clarify sai | 10 |

### Top 10 lỗi (xếp theo mức nặng)

| Bộ | ID | Loại | Câu hỏi | Gold | Top-3 truy hồi | Đã trích |
|---|---|---|---|---|---|---|
| demo_questions | d12 | refusal sai (trả lời câu phải từ chối) | Mức trợ cấp hưu trí xã hội cụ thể tại phường của tôi trong tháng này là bao nhiê | — | 89, 110, 23 | 89 |
| ood_hard | o05 | refusal sai (trả lời câu phải từ chối) | Thời hiệu khởi kiện tranh chấp hợp đồng mua bán hàng hóa là bao lâu? | — | 190, 236, 194 | 190 |
| ood_hard | o06 | refusal sai (trả lời câu phải từ chối) | Khách du lịch nước ngoài được miễn thị thực ở Việt Nam tối đa bao nhiêu ngày? | — | 41, 154, 20 | 41 |
| ood_hard | o08 | refusal sai (trả lời câu phải từ chối) | Theo Bộ luật Lao động 2012, tuổi nghỉ hưu của lao động nữ là bao nhiêu? | — | 169, 219, 139 | 169 |
| ood_hard | o09 | refusal sai (trả lời câu phải từ chối) | Luật Đất đai 2013 quy định hạn mức giao đất trồng cây hằng năm ở đồng bằng sông  | — | 176, 81, 172 | 176 |
| ood_hard | o10 | refusal sai (trả lời câu phải từ chối) | Theo Luật Căn cước công dân 2014, thẻ căn cước công dân có giá trị đến khi công  | — | 21, 23, 46 | 21 |
| ood_hard | o11 | refusal sai (trả lời câu phải từ chối) | Luật Doanh nghiệp 2014 quy định thời hạn góp vốn của công ty trách nhiệm hữu hạn | — | 75, 47, 202 | 75 |
| ood_hard | o12 | refusal sai (trả lời câu phải từ chối) | Theo Luật Đất đai 2003, thời hạn giao đất trồng cây lâu năm cho hộ gia đình là b | — | 172, 81, 176 | 172 |
| ood_hard | o13 | refusal sai (trả lời câu phải từ chối) | Luật Nhà ở 2014 cho cá nhân nước ngoài sở hữu nhà ở tối đa bao nhiêu năm? | — | 20, 19, 21 | 20 |
| ood_hard | o14 | refusal sai (trả lời câu phải từ chối) | Luật Hôn nhân và gia đình năm 2000 quy định nữ bao nhiêu tuổi thì được kết hôn? | — | 8, 14, 3 | 8 |

## Ví dụ định tính

**questions / q01 — ĐÚNG.** Người lao động làm việc đủ 12 tháng cho một người sử dụng lao động được nghỉ hằng năm bao nhiêu ngày?

> Theo quy định tại Điều 113. Nghỉ hằng năm – Bộ luật Lao động 2019 [1]: - 2. Người lao động làm việc chưa đủ 12 tháng cho một người sử dụng lao động thì số ngày nghỉ hằng năm theo tỷ lệ tương ứng với số tháng làm việc. - 1. Người lao động làm việc đủ 12 tháng cho một người sử dụng lao động thì được n

**questions / q02 — ĐÚNG.** Theo Bộ luật Lao động 2019, tuổi nghỉ hưu của lao động nam và lao động nữ trong điều kiện bình thường được quy định như thế nào?

> Theo quy định tại Điều 169. Tuổi nghỉ hưu – Bộ luật Lao động 2019 [1]: - 2. Tuổi nghỉ hưu của người lao động trong điều kiện lao động bình thường được điều chỉnh theo lộ trình cho đến khi đủ 62 tuổi đối với lao động nam vào năm 2028 và đủ 60 tuổi đối với lao động nữ vào năm 2035. - Kể từ năm 2021, t

**questions / q03 — ĐÚNG.** Thời gian thử việc tối đa đối với công việc của người quản lý doanh nghiệp là bao lâu?

> Theo quy định tại Điều 25. Thời gian thử việc – Bộ luật Lao động 2019 [1]: - 1. Không quá 180 ngày đối với công việc của người quản lý doanh nghiệp theo quy định của Luật Doanh nghiệp, Luật Quản lý, sử dụng vốn nhà nước đầu tư vào sản xuất, kinh doanh tại doanh nghiệp; - 2. Không quá 60 ngày đối với

**questions / q21 — SAI (citation sai).** Mức lương hưu hằng tháng tối đa là bao nhiêu phần trăm?

> Theo quy định tại Điều 66. Mức lương hưu hằng tháng – Luật Bảo hiểm xã hội 2024 [1]: - Trường hợp thời gian nghỉ hưu trước tuổi dưới 06 tháng thì không giảm tỷ lệ phần trăm hưởng lương hưu, từ đủ 06 tháng đến dưới 12 tháng thì giảm 1%. - a) Đối với lao động nữ bằng 45% mức bình quân tiền lương làm c

**questions / q22 — SAI (citation sai).** Lao động nam có thời gian đóng bảo hiểm xã hội cao hơn bao nhiêu năm thì được hưởng trợ cấp một lần khi nghỉ hưu?

> Theo quy định tại Điều 68. Trợ cấp một lần khi nghỉ hưu – Luật Bảo hiểm xã hội 2024 [1]: - 1. Lao động nam có thời gian đóng bảo hiểm xã hội cao hơn 35 năm, lao động nữ có thời gian đóng bảo hiểm xã hội cao hơn 30 năm thì khi nghỉ hưu, ngoài lương hưu còn được hưởng trợ cấp một lần. - Trường hợp ngư


## So sánh

Cùng bộ câu hỏi và cùng lần chạy; mỗi dòng đổi đúng một yếu tố so với cấu hình mặc định.

### BM25 / dense / hybrid và article-level tắt/bật

Độ trễ các cấu hình đo tuần tự trong cùng tiến trình (model đã nạp).

| Bộ | Cấu hình | Recall@10 | MRR@10 | Hit@1 | Citation F1 | joint_strict | Hành vi đúng | p50 / p95 (ms) |
|---|---|---:|---:|---:|---:|---:|---|---|
| questions | Hybrid + article-level (mặc định) | 1.000 | 0.973 | 0.960 | 0.933 | 0.880 | answer 24/25; refuse 5/5 | 163 / 193 |
| questions | BM25 + article-level | 1.000 | 0.921 | 0.880 | 0.773 | 0.720 | answer 20/25; refuse 5/5 | 64 / 82 |
| questions | Dense + article-level | 1.000 | 0.893 | 0.800 | 0.440 | 0.440 | answer 11/25; refuse 5/5 | 145 / 191 |
| questions | Hybrid, tắt article-level | 1.000 | 0.938 | 0.920 | 0.893 | 0.840 | answer 24/25; refuse 5/5 | 159 / 186 |
| ood_hard | Hybrid + article-level (mặc định) | — | — | — | — | — | refuse 6/27 | 156 / 193 |
| ood_hard | BM25 + article-level | — | — | — | — | — | refuse 6/27 | 59 / 77 |
| ood_hard | Dense + article-level | — | — | — | — | — | refuse 19/27 | 142 / 168 |
| ood_hard | Hybrid, tắt article-level | — | — | — | — | — | refuse 6/27 | 156 / 198 |
| robustness | Hybrid + article-level (mặc định) | 0.944 | 0.880 | 0.833 | 0.630 | 0.389 | answer 8/18 | 157 / 189 |
| robustness | BM25 + article-level | 0.944 | 0.815 | 0.722 | 0.630 | 0.389 | answer 7/18 | 57 / 83 |
| robustness | Dense + article-level | 0.556 | 0.405 | 0.333 | 0.000 | 0.000 | answer 0/18 | 151 / 167 |
| robustness | Hybrid, tắt article-level | 1.000 | 0.848 | 0.778 | 0.611 | 0.333 | answer 7/18 | 159 / 190 |
| ambiguous | Hybrid + article-level (mặc định) | — | — | — | — | — | clarify 1/10 | 141 / 186 |
| ambiguous | BM25 + article-level | — | — | — | — | — | clarify 1/10 | 51 / 95 |
| ambiguous | Dense + article-level | — | — | — | — | — | clarify 8/10 | 135 / 141 |
| ambiguous | Hybrid, tắt article-level | — | — | — | — | — | clarify 1/10 | 139 / 184 |
| demo_questions | Hybrid + article-level (mặc định) | 1.000 | 0.808 | 0.727 | 0.758 | 0.818 | answer 9/11; refuse 1/2; clarify 0/1 | 172 / 196 |
| demo_questions | BM25 + article-level | 1.000 | 0.828 | 0.727 | 0.849 | 0.818 | answer 9/11; refuse 1/2; clarify 0/1 | 71 / 86 |
| demo_questions | Dense + article-level | 0.818 | 0.697 | 0.636 | 0.091 | 0.091 | answer 1/11; refuse 2/2; clarify 1/1 | 151 / 169 |
| demo_questions | Hybrid, tắt article-level | 1.000 | 0.909 | 0.818 | 0.788 | 0.727 | answer 8/11; refuse 1/2; clarify 0/1 | 172 / 198 |

### Chỉ mục baseline vs candidate

- Baseline `data/index`: 3281 chunk; định danh manifest `8ea5b356f4333b59` (chuẩn hoá, như `/health` và `results.json`), sha256 file `manifest.json` `2ea8e68f3b5ff735`.
- Candidate **B2** (`index`): 6981 chunk, 1216 parent; định danh manifest `e92db880601a73ec` (chuẩn hoá, như `/health` và `results.json`), sha256 file `manifest.json` `9843277a2c8e7d26`; corpus `97b96ddc2032184a`; embedder `st-sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`; build tại commit `29224ae8536c`.
- **Candidate là chỉ mục dựng lại theo cấu hình, chưa xác minh đồng nhất với artifact gốc:** corpus sha256 `97b96ddc2032184a` khác sha256 của artifact tham chiếu `fd9fcdcf81d4de7b` (tham chiếu: docs/BASELINE.md (sha256 corpus B2 gốc), docs/experiments/W1-B2-CANDIDATE-INDEX-EVALUATION-2026-12-03.md (kết quả B2 gốc)). Kết quả của artifact gốc xem tài liệu đó; không gộp với số dưới đây.

| Bộ | Chỉ mục | Recall@10 | MRR@10 | Hit@1 | Citation F1 | joint_strict | Hành vi đúng | p50 / p95 (ms) |
|---|---|---:|---:|---:|---:|---:|---|---|
| questions | baseline | 1.000 | 0.973 | 0.960 | 0.933 | 0.880 | answer 24/25; refuse 5/5 | 163 / 193 |
| questions | candidate | 1.000 | 0.941 | 0.920 | 0.853 | 0.800 | answer 23/25; refuse 5/5 | 148 / 179 |
| ood_hard | baseline | — | — | — | — | — | refuse 6/27 | 156 / 193 |
| ood_hard | candidate | — | — | — | — | — | refuse 6/27 | 146 / 199 |
| robustness | baseline | 0.944 | 0.880 | 0.833 | 0.630 | 0.389 | answer 8/18 | 157 / 189 |
| robustness | candidate | 1.000 | 0.857 | 0.778 | 0.481 | 0.278 | answer 6/18 | 147 / 181 |
| ambiguous | baseline | — | — | — | — | — | clarify 1/10 | 141 / 186 |
| ambiguous | candidate | — | — | — | — | — | clarify 1/10 | 137 / 184 |
| demo_questions | baseline | 1.000 | 0.808 | 0.727 | 0.758 | 0.818 | answer 9/11; refuse 1/2; clarify 0/1 | 172 / 196 |
| demo_questions | candidate | 1.000 | 0.894 | 0.818 | 0.697 | 0.636 | answer 7/11; refuse 1/2; clarify 0/1 | 151 / 182 |

### Extractive vs LLM

LLM: `ollama / qwen2.5:14b`. Cùng chỉ mục và cấu hình truy hồi; truy hồi giống hệt ở questions 30/30, ood_hard 27/27, robustness 18/18, ambiguous 10/10, demo_questions 14/14 câu.

| Bộ | Chế độ | Recall@10 | Citation F1 | joint_strict | claim_support TB | Hành vi đúng | LLM trả lời / fallback | p50 / p95 (ms) |
|---|---|---:|---:|---:|---:|---|---|---|
| questions | extractive | 1.000 | 0.933 | 0.880 | — | answer 24/25; refuse 5/5 | 0 / 0 | 163 / 193 |
| questions | llm | 1.000 | 0.907 | 0.840 | 0.667 | answer 23/25; refuse 5/5 | 25 / 5 | 6087 / 36698 |
| ood_hard | extractive | — | — | — | — | refuse 6/27 | 0 / 0 | 156 / 193 |
| ood_hard | llm | — | — | — | 0.191 | refuse 21/27 | 21 / 0 | 5426 / 8499 |
| robustness | extractive | 0.944 | 0.630 | 0.389 | — | answer 8/18 | 0 / 0 | 157 / 189 |
| robustness | llm | 0.944 | 0.732 | 0.500 | 0.843 | answer 11/18 | 17 / 1 | 7422 / 14387 |
| ambiguous | extractive | — | — | — | — | clarify 1/10 | 0 / 0 | 141 / 186 |
| ambiguous | llm | — | — | — | 0.650 | clarify 2/10 | 8 / 2 | 13297 / 41862 |
| demo_questions | extractive | 1.000 | 0.758 | 0.818 | — | answer 9/11; refuse 1/2; clarify 0/1 | 0 / 0 | 172 / 196 |
| demo_questions | llm | 1.000 | 0.788 | 0.727 | 0.500 | answer 8/11; refuse 2/2; clarify 0/1 | 10 / 4 | 8172 / 11572 |

## Chi phí ước tính

Token và thời gian là số **đo được** trong lần chạy LLM ở trên; tiền là **ước tính** = số đo × đơn giá nhập ở dòng lệnh, quy về 1.000 câu theo tỷ lệ câu có gọi LLM quan sát được.

| Mục | Giá trị |
|---|---|
| Câu hỏi / lần gọi LLM | 99 / 93 |
| Lần gọi không có `usage` (không đo được token) | 0 |
| Token vào / ra mỗi lần gọi (TB) | 1184.5 / 123.3 |
| Token vào / ra tổng | 110162 / 11465 |
| Thời gian LLM mỗi câu (s, TB) | 9.47 |
| Extractive: thời gian mỗi câu (ms, TB) | 153.9 |
| Tự host, GPU 0.35 USD/giờ (Google Cloud Compute Engine, NVIDIA T4 on-demand, chỉ phí GPU; cloud.google.com/compute/gpus-pricing, tra 06/12/2026) | **0.9203 USD / 1.000 câu** |

Giả định: một luồng, không batch; giá GPU chỉ gồm GPU (không gồm VM/CPU/lưu trữ); extractive không gọi LLM nên không có chi phí token.

## Hạn chế

- Chỉ 7 luật; bộ dev 25 câu có đáp án, vừa dùng chọn cấu hình vừa báo cáo (CI rộng).
- Không có bộ test độc lập: bộ ngoài YuITC/BKAI chưa xác minh được quyền sử dụng nên không dùng (B5, #19).
- Bộ OOD/robustness/ambiguous/demo do nhóm tự soạn; chưa có đánh giá thủ công quy mô lớn.
- Thước đo trích dẫn và claim_support là heuristic; không đo được diễn giải sai về nghĩa.
- So sánh chỉ là một lần chạy cho mỗi cấu hình; chênh lệch nhỏ trên bộ vài chục câu có thể là nhiễu.
- Chi phí là ước tính từ token/thời gian đo được × đơn giá giả định, không phải hoá đơn.
