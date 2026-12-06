# Eval có LLM thật — kiểm tra độc lập

- Báo cáo: `/kaggle/working/ket_qua/final_out/final/llm/robustness/results.json`
- Commit: `29224ae8536c7a6df95521e3dc67e47279da2fa0`
- Chế độ: `llm:qwen2.5:14b` · LLM: `ollama / qwen2.5:14b`
- Bộ câu hỏi: `data/eval/robustness.jsonl`, 18 câu · warmup 3
- Câu do LLM sinh: 17 · fallback: 1 · claim_guard: passed=12, filtered=5, fallback=1
- `citation_faithfulness` TB (câu LLM): 1.0 · `claim_support` TB: 0.8922
- Câu trả lời được (18; 17 do LLM sinh): hit@1 0.8333 · citation F1 0.7315 · contains_all 0.6111 · joint_strict 0.5
- Độ trễ (ms, gồm cả thời gian chờ khi bị giới hạn tần suất): mean 8137.51 · p95 14386.9 · LLM mean 7999.4

## Kiểm tra độc lập (theo cả Điều được trích)

| Kiểm tra | Kết quả | Giá trị |
|---|---|---|
| Chế độ cấu hình là LLM | ĐẠT | llm:qwen2.5:14b |
| Commit trong báo cáo đúng commit đã chọn | ĐẠT | 29224ae8536c7a6df95521e3dc67e47279da2fa0 |
| Git sạch khi chạy | ĐẠT | clean |
| sha256 bộ câu hỏi khớp file trong git | ĐẠT | 3fa08b19f60a / 3fa08b19f60a |
| Có câu trả lời thật sự do LLM sinh | ĐẠT | 17/18 |
| Không có marker trỏ citation không tồn tại | ĐẠT | 0 |
| Không có số liệu lệch nguồn (câu có trích dẫn) | ĐẠT | 0 |
| Không có số liệu lạ ở câu không trích dẫn | ĐẠT | 0 |
| Không nhắc Điều ngoài nguồn | ĐẠT | 0 |

Lưu ý: 1/18 câu fallback extractive (loại lỗi: claim_guard=1); các câu này không được tính là câu LLM.

Giới hạn: một lần chạy; kiểm tra số/Điều là heuristic theo cả Điều, không bắt được diễn giải sai nghĩa khi số và Điều đều đúng.

**Kết luận: ĐẠT**
