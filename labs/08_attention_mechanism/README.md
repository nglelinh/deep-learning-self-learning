# Lab 08 — Cơ Chế Chú Ý (Scaled Dot-Product & Multi-Head Attention)

**Liên kết lý thuyết:** Chương 07 — *Cơ chế Chú ý (Attention Mechanism)*.

## 1. Bạn sẽ hiểu được gì sau khi chạy & debug bài này?
- Ý nghĩa trực giác của bộ ba **Query ($Q$), Key ($K$), Value ($V$)** và công thức cốt lõi:
  $$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V.$$
- **Tại sao phải chia cho $\sqrt{d_k}$?** Khi $d_k$ lớn (ví dụ $d_k = 64, 512$), phương sai của $q^\top k$ tăng tỉ lệ với $d_k$, đẩy `softmax` vào vùng bão hòa (gradient gần bằng 0!). Bài lab chứng minh trực tiếp điều này bằng thực nghiệm.
- Sự khác nhau giữa **Bidirectional Attention** (như BERT) và **Causal Masked Attention** (như GPT — tam giác trên bị che bằng $-\infty$ để không nhìn trộm tương lai).
- Cách **Multi-Head Attention** tách không gian $d_{\text{model}}$ thành $H$ đầu độc lập để mỗi đầu chú ý vào một mối quan hệ khác nhau.

## 2. Chạy & các điểm nên đặt Breakpoint để debug
```bash
python3 labs/08_attention_mechanism/run.py
```
1. Đặt breakpoint trong `scaled_dot_product_attention`: kiểm tra kích thước `scores [T, T]`, ma trận `mask` và tổng mỗi hàng của `weights` luôn bằng `1.0`.
2. Kiểm tra `check_gradient` cho `dQ, dK, dV` để nắm chắc cách đạo hàm truyền qua `softmax` và phép nhân ma trận!
