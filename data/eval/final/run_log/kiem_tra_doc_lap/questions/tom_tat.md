# Eval có LLM thật — kiểm tra độc lập

- Báo cáo: `/kaggle/working/ket_qua/final_out/final/llm/questions/results.json`
- Commit: `29224ae8536c7a6df95521e3dc67e47279da2fa0`
- Chế độ: `llm:qwen2.5:14b` · LLM: `ollama / qwen2.5:14b`
- Bộ câu hỏi: `data/eval/questions.jsonl`, 30 câu · warmup 3
- Câu do LLM sinh: 25 · fallback: 5 · claim_guard: passed=19, fallback=5, refusal=4, filtered=2
- `citation_faithfulness` TB (câu LLM): 0.88 · `claim_support` TB: 0.8
- Câu trả lời được (25; 20 do LLM sinh): hit@1 0.96 · citation F1 0.9067 · contains_all 0.92 · joint_strict 0.84
- Độ trễ (ms, gồm cả thời gian chờ khi bị giới hạn tần suất): mean 11774.33 · p95 36697.62 · LLM mean 11637.95

## Kiểm tra độc lập (theo cả Điều được trích)

| Kiểm tra | Kết quả | Giá trị |
|---|---|---|
| Chế độ cấu hình là LLM | ĐẠT | llm:qwen2.5:14b |
| Commit trong báo cáo đúng commit đã chọn | ĐẠT | 29224ae8536c7a6df95521e3dc67e47279da2fa0 |
| Git sạch khi chạy | ĐẠT | clean |
| sha256 bộ câu hỏi khớp file trong git | ĐẠT | f2dbc8c6cf6c / f2dbc8c6cf6c |
| Có câu trả lời thật sự do LLM sinh | ĐẠT | 25/30 |
| Không có marker trỏ citation không tồn tại | ĐẠT | 0 |
| Không có số liệu lệch nguồn (câu có trích dẫn) | ĐẠT | 0 |
| Không có số liệu lạ ở câu không trích dẫn | ĐẠT | 0 |
| Không nhắc Điều ngoài nguồn | ĐẠT | 0 |

Lưu ý: 5/30 câu fallback extractive (loại lỗi: claim_guard=5); các câu này không được tính là câu LLM.

Giới hạn: một lần chạy; kiểm tra số/Điều là heuristic theo cả Điều, không bắt được diễn giải sai nghĩa khi số và Điều đều đúng.

**Kết luận: ĐẠT**
