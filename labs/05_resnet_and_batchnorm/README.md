# Lab 05 — ResNet Skip Connection & LayerNorm: Giải Quyết Vanishing Gradient

**Liên kết lý thuyết:** Chương 04 (*ResNet*) và Chương 09 (*BatchNorm / LayerNorm*).

## 1. Bạn sẽ hiểu được gì sau khi chạy & debug bài này?
- Tại sao một mạng sâu **20 lớp không có kết nối tắt** (`Plain Net`) bị **triệt tiêu gradient (Vanishing Gradient)**: tín hiệu đạo hàm nhân liên tiếp 20 lần các ma trận Jacobian nhỏ hơn 1 nên gần như bằng $0$ ở những lớp đầu tiên.
- Cách **Residual Connection** ($y = x + F(x)$) tạo ra "đường cao tốc gradient" ($\frac{\partial y}{\partial x} = I + \frac{\partial F}{\partial x}$), giúp gradient truyền thẳng từ lớp 20 về lớp 1 mà không bị suy giảm.
- Tác dụng ổn định phương sai của **LayerNorm** khi kết hợp cùng ResNet (nền tảng của mọi Transformer hiện đại).

## 2. Chạy & các điểm nên đặt Breakpoint để debug
```bash
python3 labs/05_resnet_and_batchnorm/run.py
```
1. Đặt breakpoint ở hàm `backward_deep_net`: so sánh biến `dx` của `Plain Net` với `dx = dx_skip + dx_branch` của `ResNet` khi đi từ lớp 20 ngược về lớp 1.
2. Mở hình `outputs/lab05_vanishing_gradient_resnet.png` (trục log) để thấy khoảng cách hàng nhiều bậc độ lớn giữa chuẩn gradient của Plain Net và ResNet!
