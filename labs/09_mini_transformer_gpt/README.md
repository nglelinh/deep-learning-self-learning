# Lab 09 — Mini-GPT (Decoder-only Transformer) Hoàn Chỉnh Bằng Pure NumPy

**Liên kết lý thuyết:** Chương 08 (*Kiến trúc Transformer*) & Chương 26 (*Mô hình Ngôn ngữ Lớn — LLM*).

## 1. Bạn sẽ hiểu được gì sau khi chạy & debug bài này?
- Ghép trọn vẹn tất cả mảnh ghép của một **LLM hiện đại (kiến trúc GPT)** trong chưa tới 180 dòng NumPy thuần:
  1. **Token Embedding + Sinusoidal Positional Encoding** ($X = E_{\text{tok}} + PE$).
  2. **Pre-LayerNorm + Causal Self-Attention + Residual** ($X_1 = X + \text{Attn}(\text{LN}_1(X))$).
  3. **Pre-LayerNorm + Feed-Forward Network (MLP) + Residual** ($X_2 = X_1 + \text{FFN}(\text{LN}_2(X_1))$).
  4. **Language Modeling Head** dự đoán xác suất token kế tiếp (Next-Token Prediction) + **Autoregressive Generation**.
- Tự chạy huấn luyện trên bài toán học quy luật chuỗi `"<BOS> A B C D A B C D"` và debug xem ma trận Attention sau khi học tự động dóng hàng vào đúng các vị trí quy luật!

## 2. Chạy & các điểm nên đặt Breakpoint để debug
```bash
python3 labs/09_mini_transformer_gpt/run.py
```
1. Đặt breakpoint trong `MiniGPT.forward`: quan sát shape `[T, d_model]` đi qua từng khối con (Embedding → LN1 → Attention → Residual 1 → LN2 → FFN → Residual 2 → Logits `[T, V]`).
2. Đặt breakpoint trong `MiniGPT.generate`: xem cơ chế sinh tự hồi quy (mỗi bước thêm 1 token vừa dự đoán vào cuối ngữ cảnh rồi chạy lại forward).
