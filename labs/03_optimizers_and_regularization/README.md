# Lab 03 — Bộ Tối Ưu (SGD, Momentum, RMSProp, Adam) & Chính Quy Hóa (L2, Dropout)

**Liên kết lý thuyết:** Chương 09 (*Chính quy hóa & Dropout*) và Chương 10 (*Thuật toán Tối ưu*).

## 1. Bạn sẽ hiểu được gì sau khi chạy & debug bài này?
- **Phần A (Optimizers):** Trên thung lũng hẹp có độ cong chênh lệch lớn $f(x, y) = 0.5x^2 + 12y^2$ (ill-conditioned), tại sao **SGD** bị dao động zíc-zắc dữ dội theo trục $y$, trong khi **Momentum**, **RMSProp** và **Adam** (có hiệu chỉnh độ lệch bias-correction $\hat{m}, \hat{v}$) trượt thẳng về cực tiểu.
- **Phần B (Regularization):** Trên bài toán hồi quy có nhiễu với ít mẫu huấn luyện, quan sát trực tiếp **Overfitting** và cách **L2 Weight Decay + Inverted Dropout** giữ đường cong khớp mượt mà.

## 2. Chạy & các điểm nên đặt Breakpoint để debug
```bash
python3 labs/03_optimizers_and_regularization/run.py
```
1. Đặt breakpoint trong `run_optimizers` (phần Adam): xem `m_hat` và `v_hat` ở bước $t = 1$ — thử bỏ phần chia `(1 - beta1**t)` để thấy tác dụng của bias correction.
2. Đặt breakpoint trong `train_mlp_reg`: xem mặt nạ **Inverted Dropout** `mask = (rng.random(H.shape) >= dropout_p) / (1.0 - dropout_p)` — vì sao phải chia cho `(1 - p)` ngay lúc train để lúc test không cần nhân lại!
