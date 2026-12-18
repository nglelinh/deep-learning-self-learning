# Lab 06 — Mạng Hồi Quy (Vanilla RNN) & BPTT Từ Đầu

**Liên kết lý thuyết:** Chương 05 — *Mạng Neuron Hồi quy (RNN) và Lan truyền ngược theo thời gian (BPTT)*.

## 1. Bạn sẽ hiểu được gì sau khi chạy & debug bài này?
- Cách RNN dùng chung một ma trận trọng số $W_{hh}$ ở mọi bước thời gian: $h_t = \tanh(W_{xh} x_t + W_{hh} h_{t-1} + b_h)$.
- Cách **BPTT** (Backpropagation Through Time) truyền gradient ngược từ bước $T$ về bước $1$, nhân liên tiếp với $W_{hh}^\top$.
- Thí nghiệm trực tiếp hiện tượng **Vanishing Gradient** (khi trị riêng lớn nhất $\rho(W_{hh}) < 1$) và **Exploding Gradient** (khi $\rho(W_{hh}) > 1$), cùng kỹ thuật **Gradient Clipping** để cứu mạng khỏi bùng nổ!

## 2. Chạy & các điểm nên đặt Breakpoint để debug
```bash
python3 labs/06_rnn_from_scratch/run.py
```
1. Đặt breakpoint trong `rnn_bptt`: quan sát `dh_next` giảm dần theo cấp số nhân khi đi lùi $t = T-1 \to 0$.
2. Xem kết quả huấn luyện RNN dự đoán ký tự kế tiếp trong chuỗi tuần hoàn `"deep learning "` (character-level language model mini!).
