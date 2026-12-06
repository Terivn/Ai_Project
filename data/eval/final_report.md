# Báo cáo đánh giá cuối (W1-C6)

Sinh bởi `python scripts/run_final_eval.py`; mọi số đọc từ `data/eval/results.json` và `data/eval/final/<bộ>/results.json` của cùng lần chạy.

## Snapshot

| Mục | Giá trị |
|---|---|
| Thời điểm chạy (UTC) | `2026-12-06T08:18:15+00:00` |
| Git commit | `40a42c1` |
| Trạng thái git | `clean` |
| sha256 manifest chỉ mục | `8ea5b356f4333b59` |
| Số chunk | `3281` |
| Embedder của chỉ mục đã nạp | `st-sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| Dense search | `True` |
| Chế độ trả lời | `extractive` |
| LLM | `không dùng` |
| Warmup | `3` |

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
| questions | 89.6 / 140.5 | 135.6 | 6.2 | 0 | 0 |
| ood_hard | 93.8 / 118.0 | 116.0 | 9.7 | 0 | 0 |
| robustness | 94.1 / 138.7 | 135.4 | 7.6 | 0 | 0 |
| ambiguous | 75.5 / 106.9 | 101.5 | 9.2 | 0 | 0 |
| demo_questions | 114.3 / 154.5 | 150.6 | 6.9 | 0 | 0 |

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

## Hạn chế

- Chỉ 7 luật; bộ dev 25 câu có đáp án, vừa dùng chọn cấu hình vừa báo cáo (CI rộng).
- Không có bộ test độc lập: bộ ngoài YuITC/BKAI chưa xác minh được quyền sử dụng nên không dùng (B5, #19).
- Bộ OOD/robustness/ambiguous/demo do nhóm tự soạn; chưa có đánh giá thủ công quy mô lớn.
- Thước đo trích dẫn và claim_support là heuristic; không đo được diễn giải sai về nghĩa.
