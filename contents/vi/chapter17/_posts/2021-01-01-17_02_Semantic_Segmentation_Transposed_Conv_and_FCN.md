---
layout: post
title: 17-02 Phân đoạn Ngữ nghĩa, Tích chập Chuyển vị và FCN
chapter: '17'
order: 5
owner: "Deep Learning Course"
lang: vi
categories:
  - chapter17
---

Khác với phân loại ảnh (một nhãn cho toàn ảnh) hay phát hiện đối tượng (hộp bao quanh từng vật thể), **phân đoạn ngữ nghĩa (*semantic segmentation*)** gán nhãn lớp cho từng điểm ảnh trong ảnh đầu vào $$\mathbf{X} \in \mathbb{R}^{C \times H \times W}$$, tạo ra bản đồ phân loại $$\hat{\mathbf{Y}} \in \{1, \dots, K\}^{H \times W}$$.

## 1. Tích chập Chuyển vị (*Transposed Convolution*)

Các tầng tích chập có bước nhảy $$s > 1$$ và gộp làm giảm độ phân giải không gian của bản đồ đặc trưng. Để khôi phục kích thước gốc $$H \times W$$, ta dùng **tích chập chuyển vị** (đôi khi gọi không chính xác là *deconvolution*).

Với ma trận tích chập thường $$\mathbf{W}$$ biểu diễn phép nhân tuyến tính $$\mathbf{y} = \mathbf{W}\mathbf{x}$$ (làm giảm chiều từ $$n_{\text{in}}$$ xuống $$n_{\text{out}}$$), tích chập chuyển vị nhân đầu vào với ma trận chuyển vị $$\mathbf{W}^\top$$ để ánh xạ ngược về không gian kích thước lớn hơn. Với đầu vào kích thước $$h$$, nhân $$k$$, bước nhảy $$s$$ và đệm $$p$$, kích thước đầu ra của tích chập chuyển vị 1D là:

$$
h_{\text{out}} = (h - 1)\,s - 2p + k.
$$

Nếu chọn nhân kích thước $$k = 2s$$ và $$p = s/2$$ (khi $$s$$ chẵn), độ phân giải tăng chính xác $$s$$ lần. Khi khởi tạo trọng số của tích chập chuyển vị theo bộ lọc nội suy song tuyến (*bilinear interpolation*), phép phóng đại giữ được tính trơn không gian ngay từ đầu và tránh hiện tượng lưới bàn cờ (*checkerboard artifacts*).

## 2. Mạng Tích chập Hoàn toàn (*Fully Convolutional Networks — FCN*)

**FCN** (Long, Shelhamer & Darrell, 2015) biến một mạng phân loại ảnh tiền huấn luyện (như ResNet-18) thành bộ phân đoạn theo từng điểm ảnh bằng ba bước:

1. **Bỏ tầng Global Average Pooling và tầng tuyến tính cuối** của mạng xương sống, giữ lại bản đồ đặc trưng không gian $$\mathbf{F} \in \mathbb{R}^{C_f \times H/s \times W/s}$$ (với ResNet, $$s = 32$$).
2. **Tích chập $$1 \times 1$$** chiếu số kênh từ $$C_f$$ xuống đúng số lớp $$K$$, thu được bản đồ logit thô ở độ phân giải $$H/32 \times W/32$$.
3. **Tích chập chuyển vị** với bước nhảy $$s = 32$$ (khởi tạo song tuyến) phóng đại bản đồ logit về kích thước $$K \times H \times W$$. Để cải thiện biên sắc nét hơn (FCN-16s, FCN-8s), kết hợp thêm kết nối tắt từ các tầng trung gian có độ phân giải $$H/16$$ và $$H/8$$.

## 3. Hàm Mất mát và Thước đo Đánh giá

Mất mát huấn luyện là trung bình cross-entropy trên từng điểm ảnh:

$$
\mathcal{L} = -\frac{1}{HW} \sum_{i=1}^H \sum_{j=1}^W \ln \hat{p}_{y_{ij}}(i, j).
$$

Thước đo chuẩn đánh giá phân đoạn ngữ nghĩa là **mIoU (Mean Intersection over Union)** trung bình trên $$K$$ lớp:

$$
\text{mIoU} = \frac{1}{K} \sum_{c=1}^K \frac{\text{TP}_c}{\text{TP}_c + \text{FP}_c + \text{FN}_c}.
$$

## 4. Cài đặt Khung FCN Gọn trong PyTorch

```python
import torch
import torch.nn as nn

def bilinear_kernel(in_channels: int, out_channels: int, kernel_size: int) -> torch.Tensor:
    factor = (kernel_size + 1) // 2
    center = factor - 1 if kernel_size % 2 == 1 else factor - 0.5
    og = (torch.arange(kernel_size).reshape(-1, 1), torch.arange(kernel_size).reshape(1, -1))
    filt = (1 - torch.abs(og[0] - center) / factor) * (1 - torch.abs(og[1] - center) / factor)
    weight = torch.zeros((in_channels, out_channels, kernel_size, kernel_size))
    weight[range(in_channels), range(out_channels), :, :] = filt
    return weight

class SimpleFCN(nn.Module):
    def __init__(self, backbone_out_ch: int, num_classes: int, stride: int = 32):
        super().__init__()
        self.proj = nn.Conv2d(backbone_out_ch, num_classes, kernel_size=1)
        self.upsample = nn.ConvTranspose2d(
            num_classes, num_classes, kernel_size=2 * stride, stride=stride, padding=stride // 2, bias=False
        )
        self.upsample.weight.data.copy_(bilinear_kernel(num_classes, num_classes, 2 * stride))

    def forward(self, feat_map: torch.Tensor) -> torch.Tensor:
        return self.upsample(self.proj(feat_map))
```

## Tài liệu tham khảo

- Long, J., Shelhamer, E., & Darrell, T. (2015). *Fully Convolutional Networks for Semantic Segmentation*. CVPR.
- Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. (2023). *Dive into Deep Learning*, Mục 14.9–14.11.
