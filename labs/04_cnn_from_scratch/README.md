# Lab 04 — Mạng Tích Chập 2D (CNN) Từ Đầu: Conv2D, MaxPool2D & Feature Maps

**Liên kết lý thuyết:** Chương 04 — *Mạng Neuron Tích chập (CNN)*.

## 1. Bạn sẽ hiểu được gì sau khi chạy & debug bài này?
- Cách phép tích chập **Conv2D** trượt bộ lọc $3 \times 3$ trên ảnh đầu vào `[N, C_in, H, W]` để trích xuất đặc trưng cục bộ (cạnh ngang, cạnh dọc, góc chéo).
- Cách tính đạo hàm ngược qua **Conv2D** và **MaxPool2D** (chỉ truyền gradient về đúng vị trí `argmax` thắng cuộc trong cửa sổ pooling!).
- Kiểm chứng gradient giải tích của bộ lọc `Conv2D` bằng `check_gradient`.

## 2. Sơ đồ kiến trúc & kích thước tensor
```text
Input [N, 1, 8, 8]
  --> Conv2D (4 filters, 3x3, stride=1, pad=0) --> [N, 4, 6, 6]
  --> ReLU --> MaxPool2D (2x2, stride=2)       --> [N, 4, 3, 3]
  --> Flatten [N, 36] --> Linear [36, 3]       --> Softmax (3 lớp: Dấu +, Chữ X, Hình vuông)
```

## 3. Chạy & các điểm nên đặt Breakpoint để debug
```bash
python3 labs/04_cnn_from_scratch/run.py
```
1. Đặt breakpoint trong `conv2d_forward`: theo dõi kích thước `out_h = H - kH + 1` và cách từng patch `X[:, :, i:i+kH, j:j+kW]` nhân với bộ lọc `W`.
2. Đặt breakpoint trong `maxpool2d_backward`: quan sát cách `dX` chỉ nhận giá trị khác 0 tại đúng ô lớn nhất của mỗi cửa sổ $2 \times 2$.
3. Mở hình `outputs/lab04_cnn_filters_and_maps.png` để xem ảnh mẫu, 4 bộ lọc $3 \times 3$ mạng tự học được và bản đồ đặc trưng (feature maps).
