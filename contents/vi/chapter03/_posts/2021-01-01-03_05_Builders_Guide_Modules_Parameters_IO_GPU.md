---
layout: post
title: "03-05 Hướng dẫn Xây dựng Mô hình: Module, Tham số, Lưu trữ và GPU"
chapter: '03'
order: 14
owner: "Deep Learning Course"
lang: vi
categories:
  - chapter03
---

Khi kiến trúc mạng vượt ra ngoài chuỗi tầng tuần tự đơn giản, việc tổ chức mã nguồn theo khối (*module*), quản lý tham số, khởi tạo trễ, lưu trữ trọng số và phân bổ thiết bị GPU quyết định trực tiếp đến khả năng mở rộng và tái lập thực nghiệm.

## 1. Tầng và Khối (`nn.Module`)

Trong PyTorch, mọi tầng đơn lẻ, khối con và toàn bộ mô hình đều kế thừa lớp `nn.Module`. Một lớp con tối thiểu gồm:

- `__init__`: khai báo các tầng con và tham số học được (`nn.Parameter`).
- `forward(self, x)`: định nghĩa phép tính lan truyền xuôi, cho phép chèn luồng điều khiển Python (rẽ nhánh, vòng lặp, kết nối tắt, chia sẻ trọng số).

`nn.Sequential` là trường hợp đặc biệt cho chuỗi tầng nối tiếp, nhưng lớp con `nn.Module` linh hoạt hơn khi mạng có nhiều nhánh hoặc trạng thái trung gian.

## 2. Quản lý Tham số và Chia sẻ Trọng số

- **Truy cập tham số:** `model.named_parameters()` duyệt mọi tensor học được cùng tên phân cấp; `model.state_dict()` trả về từ điển chứa cả tham số lẫn bộ đệm (*buffer*, như trung bình trượt của BatchNorm).
- **Khởi tạo tùy chỉnh:** dùng `model.apply(init_fn)` để áp dụng khởi tạo Xavier/He theo từng loại tầng.
- **Chia sẻ trọng số (*Parameter Tying*):** gán cùng một đối tượng tầng cho nhiều vị trí trong `forward`; khi lan truyền ngược, gradient từ mọi vị trí dùng chung được cộng dồn tự động vào cùng tensor `.grad`.

## 3. Khởi tạo Trễ (*Lazy Initialization*)

Với các mạng tích chập sâu, việc tính tay số chiều đầu vào của tầng tuyến tính đầu tiên sau phép làm phẳng (*flatten*) dễ nhầm lẫn. Các tầng trễ như `nn.LazyLinear` và `nn.LazyConv2d` trì hoãn việc cấp phát ma trận trọng số cho tới lượt chạy xuôi đầu tiên với một batch mẫu (*dummy forward pass*), lúc đó kích thước đầu vào được suy ra tự động.

## 4. Tầng Tùy chỉnh (*Custom Layers*)

Có hai loại tầng tùy chỉnh phổ biến:

1. **Tầng không tham số:** chỉ cài đặt phép biến đổi trong `forward` (ví dụ căn giữa đầu vào theo trung bình).
2. **Tầng có tham số:** bọc tensor bằng `nn.Parameter(torch.randn(...))` để PyTorch tự động đăng ký vào `parameters()` và theo dõi gradient.

## 5. Lưu và Nạp Mô hình (File I/O)

Chuẩn thực hành là lưu `state_dict()` thay vì lưu nguyên đối tượng Python bằng `pickle`, giúp mã nguồn độc lập với cấu trúc thư mục và tên lớp:

- **Chỉ lưu trọng số suy luận:** `torch.save(model.state_dict(), "weights.pt")`.
- **Lưu điểm kiểm tra huấn luyện (*checkpoint*):** lưu kèm `optimizer.state_dict()`, chỉ số `epoch` và mất mát tốt nhất để có thể tiếp tục huấn luyện chính xác.

## 6. Thực thi trên GPU

Mọi toán hạng trong cùng một phép tính PyTorch phải nằm trên cùng một thiết bị (CPU hoặc cùng một GPU). Quy ước chuẩn là tạo đối tượng `device`, chuyển mô hình và từng mini-batch sang thiết bị đó bằng `.to(device)`, đồng thời chú ý tránh chuyển dữ liệu qua lại CPU–GPU bên trong vòng lặp huấn luyện vì băng thông PCIe nhỏ hơn rất nhiều so với băng thông bộ nhớ GPU (HBM).

## 7. Mã Minh họa Tổng hợp

```python
import torch
import torch.nn as nn

class CenteredLinear(nn.Module):
    """Tầng tùy chỉnh căn giữa đầu vào rồi áp dụng biến đổi tuyến tính."""
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(in_features, out_features) * (in_features ** -0.5))
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_centered = x - x.mean(dim=-1, keepdim=True)
        return x_centered @ self.weight + self.bias

class FlexibleMLP(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.in_proj = nn.LazyLinear(64)          # Khởi tạo trễ: không cần khai báo in_features
        self.shared = CenteredLinear(64, 64)      # Chia sẻ trọng số giữa hai bước
        self.head = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.in_proj(x))
        h = torch.relu(self.shared(h)) + h        # Kết nối phần dư
        h = torch.relu(self.shared(h)) + h        # Tái sử dụng cùng tham số self.shared
        return self.head(h)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = FlexibleMLP(num_classes=5).to(device)

# Lượt xuôi mẫu để kích hoạt khởi tạo trễ trước khi kiểm tra tham số
dummy = torch.randn(4, 16, device=device)
_ = model(dummy)

# Lưu và nạp lại state_dict
torch.save({"model": model.state_dict()}, "/tmp/flexible_mlp.pt")
ckpt = torch.load("/tmp/flexible_mlp.pt", map_location=device, weights_only=True)
model.load_state_dict(ckpt["model"])
```

## Tài liệu tham khảo

- Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. (2023). *Dive into Deep Learning*, Chương 6 (Builders' Guide).
