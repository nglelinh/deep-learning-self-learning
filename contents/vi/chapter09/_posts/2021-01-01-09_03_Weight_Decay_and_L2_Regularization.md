---
layout: post
title: 09-03 Suy giảm Trọng số (Weight Decay) và Chính quy hóa L2
chapter: '09'
order: 8
owner: "Deep Learning Course"
lang: vi
categories:
  - chapter09
---

**Suy giảm trọng số (*weight decay*)** là kỹ thuật kiểm soát độ phức tạp mô hình phổ biến nhất trong huấn luyện mạng nơ-ron. Bằng cách ràng buộc chuẩn của vector trọng số, kỹ thuật này hạn chế việc mô hình khớp theo nhiễu trong dữ liệu huấn luyện.

## 1. Hàm Mục tiêu Phạt $$L_2$$

Thay vì cực tiểu hóa mất mát thực nghiệm $$L(\mathbf{w}, b)$$, ta cộng thêm số hạng phạt bình phương chuẩn Euclid (chuẩn $$L_2$$) của trọng số với hệ số chính quy hóa $$\lambda \ge 0$$:

$$
L_{\text{reg}}(\mathbf{w}, b) = L(\mathbf{w}, b) + \frac{\lambda}{2} \Vert \mathbf{w} \Vert_2^2.
$$

Thông thường **không** áp dụng phạt $$L_2$$ lên hệ số chặn (*bias*) $$b$$ và các tham số tỷ lệ của LayerNorm/BatchNorm, vì chúng không làm tăng độ cong phức tạp theo hướng đặc trưng đầu vào.

## 2. Quy tắc Cập nhật và Diễn giải

### 2.1 Dưới SGD
Đạo hàm của số hạng phạt là $$\lambda \mathbf{w}$$, nên bước cập nhật SGD với tốc độ học $$\eta$$ trở thành:

$$
\mathbf{w}_{t+1} = \mathbf{w}_t - \eta \left(\nabla_{\mathbf{w}} L(\mathbf{w}_t) + \lambda \mathbf{w}_t\right) = (1 - \eta\lambda)\mathbf{w}_t - \eta \nabla_{\mathbf{w}} L(\mathbf{w}_t).
$$

Trước khi trừ gradient, mỗi tọa độ trọng số bị co lại theo hệ số $$(1 - \eta\lambda) < 1$$ — đây là nguồn gốc của tên gọi *weight decay*.

### 2.2 Diễn giải Hình học và Bayes
- **Hình học (tối ưu có ràng buộc):** theo nhân tử Lagrange, bài toán phạt $$\lambda$$ tương đương việc cực tiểu hóa $$L(\mathbf{w})$$ trong hình cầu $$\Vert \mathbf{w} \Vert_2^2 \le C(\lambda)$$. Đường đồng mức của hàm mất mát tiếp xúc với hình cầu tại nghiệm có chuẩn nhỏ hơn nghiệm không ràng buộc.
- **Thống kê Bayes (MAP):** phạt $$\frac{\lambda}{2}\Vert \mathbf{w} \Vert_2^2$$ tương đương đặt phân phối tiên nghiệm Gaussian đẳng hướng $$\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \sigma_w^2 \mathbf{I})$$ với $$\lambda \propto 1/\sigma_w^2$$ và lấy ước lượng hậu nghiệm cực đại (MAP).

## 3. Phân biệt Phạt $$L_2$$ và Suy giảm Trọng số Tách rời (Adam vs. AdamW)

Với SGD thuần túy, phạt $$L_2$$ và suy giảm trọng số là tương đương. Tuy nhiên, với các bộ tối ưu thích nghi như **Adam** (chia gradient cho $$\sqrt{\hat{v}_t} + \varepsilon$$):

- **Adam + phạt $$L_2$$:** số hạng $$\lambda \mathbf{w}_t$$ đi vào gradient nên cũng bị chia bởi $$\sqrt{\hat{v}_t}$$; các trọng số có gradient lịch sử lớn chịu mức suy giảm nhỏ hơn dự định.
- **AdamW (Decoupled Weight Decay):** tách riêng bước co trọng số khỏi phép chia thích nghi:

$$
\mathbf{w}_{t+1} = (1 - \eta\lambda)\mathbf{w}_t - \eta \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \varepsilon}.
$$

Cơ chế tách rời này giúp tách biệt siêu tham số $$\lambda$$ khỏi tốc độ học thích nghi và cải thiện rõ khả năng tổng quát hóa ở CNN lẫn Transformer.

## 4. Cài đặt Đúng Chuẩn trong PyTorch (Tách Nhóm Tham số)

```python
import torch
import torch.nn as nn

def configure_optimizer(model: nn.Module, lr: float = 1e-3, weight_decay: float = 0.01):
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # Không áp dụng weight decay cho bias và tham số 1D (LayerNorm/BatchNorm)
        if param.ndim < 2 or name.endswith("bias"):
            no_decay.append(param)
        else:
            decay.append(param)
    return torch.optim.AdamW([
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=lr)
```

## Tài liệu tham khảo

- Loshchilov, I., & Hutter, F. (2019). *Decoupled Weight Decay Regularization* (AdamW). ICLR.
- Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. (2023). *Dive into Deep Learning*, Mục 3.7 (Weight Decay).
