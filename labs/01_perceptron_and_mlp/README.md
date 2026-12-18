# Lab 01 — Perceptron, Hàm Kích Hoạt & MLP (Bài toán XOR)

**Liên kết lý thuyết:** Chương 02 — *Mạng Neuron, Perceptron và Hàm Kích Hoạt*.

## 1. Bạn sẽ hiểu được gì sau khi chạy & debug bài này?
- Tại sao **Perceptron 1 lớp** (mô hình tuyến tính $\hat{y} = \sigma(w^\top x + b)$) **bất lực** trước bài toán **XOR** (không tách tuyến tính được).
- Cách **MLP 2 lớp** dùng lớp ẩn phi tuyến ($h = \tanh(W_1 x + b_1)$) "bẻ cong" không gian đầu vào để 4 điểm XOR trở nên tách tuyến tính được.
- Tự tay kiểm chứng công thức **Backpropagation** bằng hàm `check_gradient` (sai phân hữu hạn).

## 2. Sơ đồ luồng dữ liệu & kích thước tensor
```text
X [4, 2] --(W1 [2, 8] + b1 [1, 8])--> Z1 [4, 8] --(tanh)--> H [4, 8]
         --(W2 [8, 1] + b2 [1, 1])--> Z2 [4, 1] --(sigmoid)--> Y_hat [4, 1]
```

## 3. Chạy & các điểm nên đặt Breakpoint để debug
```bash
python3 labs/01_perceptron_and_mlp/run.py
```
1. Đặt breakpoint ở hàm `mlp_forward`: quan sát ma trận `H` (4 điểm trong không gian 8 chiều) — đây là cách mạng tự tạo đặc trưng mới.
2. Đặt breakpoint ở hàm `mlp_backward`: kiểm tra công thức `dZ2 = (y_hat - y) / N` (sự rút gọn đẹp mắt giữa Binary Cross-Entropy và Sigmoid!).
3. Mở hình `outputs/lab01_xor_decision_boundary.png` để so sánh trực tiếp đường phân chia tuyến tính của Perceptron với miền phân chia cong của MLP.

## 4. Thử nghiệm nhỏ để tự phá & hiểu sâu
- Đổi hàm kích hoạt ở lớp ẩn từ `tanh` sang **tuyến tính** (`H = Z1`, `dZ1 = dH`): xem MLP 2 lớp có còn giải được XOR không? *(Gợi ý: tích hai phép biến đổi tuyến tính vẫn là tuyến tính!)*
- Đổi số neuron ẩn `hidden_dim = 2` (mức tối thiểu cho XOR) và thử đổi `seed` để thấy hiện tượng cực tiểu địa phương.
