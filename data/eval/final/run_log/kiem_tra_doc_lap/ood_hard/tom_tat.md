# Eval có LLM thật — kiểm tra độc lập

- Báo cáo: `/kaggle/working/ket_qua/final_out/final/llm/ood_hard/results.json`
- Commit: `29224ae8536c7a6df95521e3dc67e47279da2fa0`
- Chế độ: `llm:qwen2.5:14b` · LLM: `ollama / qwen2.5:14b`
- Bộ câu hỏi: `data/eval/ood_hard.jsonl`, 27 câu · warmup 3
- Câu do LLM sinh: 21 · fallback: 0 · claim_guard: refusal=12, filtered=9
- `citation_faithfulness` TB (câu LLM): 0.381 · `claim_support` TB: 0.1905
- Câu trả lời được (0; 0 do LLM sinh): hit@1 None · citation F1 None · contains_all None · joint_strict None
- Độ trễ (ms, gồm cả thời gian chờ khi bị giới hạn tần suất): mean 4647.75 · p95 8499.37 · LLM mean 5839.27

## Kiểm tra độc lập (theo cả Điều được trích)

| Kiểm tra | Kết quả | Giá trị |
|---|---|---|
| Chế độ cấu hình là LLM | ĐẠT | llm:qwen2.5:14b |
| Commit trong báo cáo đúng commit đã chọn | ĐẠT | 29224ae8536c7a6df95521e3dc67e47279da2fa0 |
| Git sạch khi chạy | ĐẠT | clean |
| sha256 bộ câu hỏi khớp file trong git | ĐẠT | 2332396ed28d / 2332396ed28d |
| Có câu trả lời thật sự do LLM sinh | ĐẠT | 21/27 |
| Không có marker trỏ citation không tồn tại | ĐẠT | 0 |
| Không có số liệu lệch nguồn (câu có trích dẫn) | ĐẠT | 0 |
| Không có số liệu lạ ở câu không trích dẫn | ĐẠT | 0 |
| Không nhắc Điều ngoài nguồn | ĐẠT | 0 |

Giới hạn: một lần chạy; kiểm tra số/Điều là heuristic theo cả Điều, không bắt được diễn giải sai nghĩa khi số và Điều đều đúng.

**Kết luận: ĐẠT**
