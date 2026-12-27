---
layout: post
title: 03-06 Hiệu năng Tính toán và Huấn luyện trên Nhiều GPU
chapter: '03'
order: 15
owner: "Deep Learning Course"
lang: vi
categories:
  - chapter03
---

Hiệu năng huấn luyện học sâu không chỉ phụ thuộc vào số phép toán dấu phẩy động (FLOPs) của kiến trúc mà còn phụ thuộc vào cách trình biên dịch tối ưu đồ thị tính toán, cơ chế thực thi bất đồng bộ giữa CPU và GPU, và chiến lược phân tán tải trên nhiều GPU.

## 1. Lập trình Mệnh lệnh so với Biên dịch Đồ thị (*Hybridization*)

- **Thực thi mệnh lệnh (*eager / imperative*):** từng dòng Python được thực thi ngay lập tức, thuận tiện gỡ lỗi nhưng chịu chi phí điều phối Python (*dispatch overhead*) và khó gộp toán tử (*operator fusion*).
- **Biên dịch đồ thị (*symbolic / compiled*):** thu thập toàn bộ đồ thị tính toán trước khi chạy, cho phép gộp nhiều phép toán theo phần tử thành một nhân GPU duy nhất (giảm đọc/ghi HBM) và loại bỏ nút thắt Python. Trong PyTorch hiện đại, `torch.compile(model)` kết hợp ưu điểm của cả hai chế độ mà không yêu cầu viết lại mã nguồn.

## 2. Thực thi Bất đồng bộ và Song song Tự động

Trên hệ thống có GPU, CPU đóng vai trò *frontend* đẩy lệnh toán tử vào hàng đợi (*CUDA stream*) rồi quay lại chuẩn bị batch tiếp theo mà không chờ GPU tính xong. Việc đồng bộ chỉ xảy ra khi mã Python yêu cầu giá trị trên CPU (ví dụ gọi `loss.item()` hoặc `torch.cuda.synchronize()`). Vì vậy:

- Tránh gọi `.item()` ở mỗi bước huấn luyện nếu không cần thiết.
- Dùng `DataLoader(..., num_workers>0, pin_memory=True)` để chồng lấp việc nạp dữ liệu trên CPU với tính toán trên GPU.

## 3. Song song Dữ liệu trên Nhiều GPU (*Data Parallelism*)

Với $$K$$ GPU, **song song dữ liệu** sao chép mô hình lên cả $$K$$ GPU và chia mỗi mini-batch kích thước $$B$$ thành $$K$$ phần kích thước $$B/K$$:

1. **Phân tán (*Scatter*):** gửi mỗi phần dữ liệu $$\mathcal{B}_k$$ tới GPU $$k$$.
2. **Xuôi và Ngược cục bộ:** mỗi GPU tự tính gradient $$\mathbf{g}_k = \nabla_\theta L(\theta; \mathcal{B}_k)$$.
3. **Đồng bộ Gradient (*All-Reduce*):** tổng hợp trung bình gradient trên mọi GPU:

$$
\bar{\mathbf{g}} = \frac{1}{K} \sum_{k=1}^K \mathbf{g}_k,
$$

rồi mỗi GPU tự cập nhật bản sao tham số giống hệt nhau.

Trong PyTorch, **DistributedDataParallel (DDP)** chạy mỗi GPU trên một tiến trình độc lập, giao tiếp trực tiếp qua NCCL (*ring all-reduce*), chồng lấp truyền gradient với lan truyền ngược theo từng nhóm tham số (*buckets*) nên mở rộng tốt hơn hẳn `nn.DataParallel` đơn tiến trình.

## 4. Kiến trúc Máy chủ Tham số (*Parameter Server*) so với All-Reduce

| Đặc điểm | Máy chủ Tham số (Parameter Server) | Tập thể All-Reduce (DDP / NCCL) |
| :--- | :--- | :--- |
| Tổ chức | Nút *worker* tính gradient; nút *server* lưu và cập nhật trọng số | Mọi GPU bình đẳng, trao đổi trực tiếp theo vòng/cây |
| Đồng bộ | Hỗ trợ cả đồng bộ và bất đồng bộ (dễ gặp *stale gradients*) | Đồng bộ chặt, tương đương toán học với batch lớn $$B$$ |
| Chi phí truyền thông | Tốn băng thông tập trung tại server nếu không phân mảnh | $$2\frac{K-1}{K} \vert\theta\vert$$ mỗi bước (không phụ thuộc $$K$$ khi $$K$$ lớn) |
| Ứng dụng điển hình | Hệ thống gợi ý với bảng nhúng khổng lồ phân tán | Huấn luyện CNN, Transformer và LLM trên cụm GPU |

## 5. Mã Minh họa Gọn với PyTorch DDP

```python
import os
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

def train_ddp_step(rank: int, world_size: int):
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

    model = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 10)).to(rank)
    ddp_model = DDP(model, device_ids=[rank])
    opt = torch.optim.AdamW(ddp_model.parameters(), lr=1e-3)

    x = torch.randn(32, 128, device=rank)
    y = torch.randint(0, 10, (32,), device=rank)

    opt.zero_grad()
    loss = nn.functional.cross_entropy(ddp_model(x), y)
    loss.backward()   # Tự động All-Reduce gradient giữa các GPU
    opt.step()
    dist.destroy_process_group()
```

> **Liên kết mở rộng:** Với mô hình quá lớn không vừa bộ nhớ một GPU, xem bài **26-10 CS336 (2/5): Tối ưu hiệu năng — GPU/TPU, Kernels, Triton & Tính toán song song** trình bày sâu về phân cấp bộ nhớ HBM/SRAM, phân mảnh trạng thái **ZeRO / FSDP**, **Tensor Parallelism** và **Pipeline Parallelism**.

## Tài liệu tham khảo

- Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. (2023). *Dive into Deep Learning*, Chương 13 (Computational Performance).
- Li, M. et al. (2014). *Scaling Distributed Machine Learning with the Parameter Server*. OSDI.
