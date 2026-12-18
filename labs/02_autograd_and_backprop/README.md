# Lab 02 — Tự Xây Dựng Bộ Máy Autograd & Backpropagation (Mini-PyTorch)

**Liên kết lý thuyết:** Chương 03 — *Lan truyền ngược (Backpropagation) và Đồ thị tính toán*.

## 1. Bạn sẽ hiểu được gì sau khi chạy & debug bài này?
- Cách PyTorch / JAX tự động tính đạo hàm bên dưới nắp ca-pô: xây dựng **Đồ thị tính toán (Computation Graph / DAG)** khi chạy `forward` và duyệt ngược theo **thứ tự tô-pô (topological sort)** khi gọi `.backward()`.
- Tại sao trong PyTorch phải gọi `zero_grad()` trước mỗi bước tối ưu (vì gradient luôn được **cộng dồn** `+=` cho các nút có nhiều nhánh rẽ!).
- Kiểm chứng trực tiếp bộ máy Autograd tự viết bằng đạo hàm số (sai số $< 10^{-7}$).

## 2. Chạy & các điểm nên đặt Breakpoint để debug
```bash
python3 labs/02_autograd_and_backprop/run.py
```
1. Đặt breakpoint trong `Value.backward()`: quan sát danh sách `topo` (thứ tự các nút từ đầu vào đến loss) và cách `node._backward()` đẩy `grad` ngược từ cuối về đầu.
2. Quan sát phép tính `x * x` (nút `x` xuất hiện hai lần): xem `+=` cộng dồn hai nhánh thành $2x$ như thế nào.
3. Mở hình `outputs/lab02_autograd_training.png` để xem mạng neuron xây hoàn toàn bằng lớp `Value` tự viết phân loại dữ liệu hình tròn đồng tâm (2 vòng tròn).
