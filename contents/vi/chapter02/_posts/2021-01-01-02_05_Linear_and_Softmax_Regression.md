---
layout: post
title: 02-05 Hồi quy Tuyến tính và Hồi quy Softmax
chapter: '02'
order: 10
owner: "Deep Learning Course"
lang: vi
categories:
  - chapter02
---

Hồi quy tuyến tính và hồi quy softmax là hai mô hình mạng nơ-ron đơn tầng cơ bản nhất cho bài toán hồi quy và phân loại đa lớp. Mọi mạng sâu hiện đại đều có thể xem là sự ghép nối một bộ trích xuất đặc trưng phi tuyến với một tầng tuyến tính hoặc softmax ở đầu ra.

## 1. Hồi quy Tuyến tính (Linear Regression)

### 1.1 Mô hình và Hàm mất mát

Với vector đặc trưng $$\mathbf{x} \in \mathbb{R}^d$$, hồi quy tuyến tính dự đoán giá trị liên tục $$\hat{y} \in \mathbb{R}$$ bằng một ánh xạ afin:

$$
\hat{y} = \mathbf{w}^\top \mathbf{x} + b.
$$

Trên tập dữ liệu $$\{(\mathbf{x}_i, y_i)\}_{i=1}^n$$ biểu diễn dưới dạng ma trận $$\mathbf{X} \in \mathbb{R}^{n \times d}$$ và vector $$\mathbf{y} \in \mathbb{R}^n$$, hàm mất mát bình phương trung bình (MSE) là:

$$
L(\mathbf{w}, b) = \frac{1}{2n} \sum_{i=1}^n (\mathbf{w}^\top \mathbf{x}_i + b - y_i)^2 = \frac{1}{2n} \Vert \mathbf{X}\mathbf{w} + b\mathbf{1} - \mathbf{y} \Vert_2^2.
$$

### 1.2 Nghiệm đóng và Tối ưu bằng Gradient

Gộp hệ số chặn $$b$$ vào $$\mathbf{w}$$ bằng cách thêm cột toàn $$1$$ vào $$\mathbf{X}$$, điều kiện đạo hàm bậc nhất bằng $$0$$ cho phương trình chuẩn (*normal equation*):

$$
\mathbf{X}^\top \mathbf{X} \mathbf{w}^* = \mathbf{X}^\top \mathbf{y} \implies \mathbf{w}^* = (\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top \mathbf{y}
$$

khi $$\mathbf{X}^\top \mathbf{X}$$ khả nghịch. Phép nghịch đảo tốn $$O(d^3)$$, nên với số chiều hoặc tập dữ liệu lớn ta dùng hạ gradient theo mini-batch (SGD):

$$
\mathbf{w} \leftarrow \mathbf{w} - \frac{\eta}{\vert \mathcal{B}\vert} \sum_{i \in \mathcal{B}} (\mathbf{w}^\top \mathbf{x}_i + b - y_i)\mathbf{x}_i, \qquad b \leftarrow b - \frac{\eta}{\vert \mathcal{B}\vert} \sum_{i \in \mathcal{B}} (\mathbf{w}^\top \mathbf{x}_i + b - y_i).
$$

### 1.3 Diễn giải Xác suất

Nếu giả sử $$y = \mathbf{w}^\top \mathbf{x} + b + \varepsilon$$ với nhiễu Gaussian $$\varepsilon \sim \mathcal{N}(0, \sigma^2)$$, thì cực tiểu hóa MSE trùng khớp hoàn toàn với ước lượng hợp lý cực đại (MLE) của $$(\mathbf{w}, b)$$.

## 2. Hồi quy Softmax (Softmax Regression)

### 2.1 Mô hình và Phân phối Xác suất

Với bài toán phân loại $$q$$ lớp, mạng đơn tầng ánh xạ $$\mathbf{x} \in \mathbb{R}^d$$ sang vector logit $$\mathbf{o} = \mathbf{W}^\top \mathbf{x} + \mathbf{b} \in \mathbb{R}^q$$ (với $$\mathbf{W} \in \mathbb{R}^{d \times q}$$), rồi biến đổi thành phân phối xác suất qua hàm softmax:

$$
\hat{y}_j = \text{softmax}(\mathbf{o})_j = \frac{\exp(o_j)}{\sum_{k=1}^q \exp(o_k)}, \qquad j = 1, \dots, q.
$$

Hàm softmax đảm bảo $$\hat{y}_j > 0$$ và $$\sum_{j=1}^q \hat{y}_j = 1$$, đồng thời giữ nguyên thứ tự giữa các logit.

### 2.2 Hàm mất mát Cross-Entropy và Gradient

Biểu diễn nhãn thật bằng vector one-hot $$\mathbf{y} \in \{0,1\}^q$$ (với $$y_c = 1$$ cho lớp đúng $$c$$). Hàm mất mát cross-entropy (âm log-likelihood của phân phối hạng mục) là:

$$
\ell(\mathbf{y}, \hat{\mathbf{y}}) = -\sum_{j=1}^q y_j \ln \hat{y}_j = -\ln \hat{y}_c = -o_c + \ln \sum_{k=1}^q \exp(o_k).
$$

Đạo hàm theo logit $$o_j$$ có dạng gọn:

$$
\frac{\partial \ell(\mathbf{y}, \hat{\mathbf{y}})}{\partial o_j} = \hat{y}_j - y_j.
$$

Sai số gradient chính là hiệu giữa xác suất dự đoán và phân phối mục tiêu.

### 2.3 Ổn định Số học bằng Log-Sum-Exp

Khi $$o_j$$ lớn, $$\exp(o_j)$$ dễ tràn số (*overflow*). Vì softmax bất biến với phép dịch hằng số $$m = \max_k o_k$$, ta luôn tính:

$$
\ln \hat{y}_j = (o_j - m) - \ln \sum_{k=1}^q \exp(o_k - m).
$$

Trong PyTorch, `nn.CrossEntropyLoss` gộp trực tiếp `LogSoftmax` và `NLLLoss` theo công thức ổn định này, nên mô hình trả về logit thô $$\mathbf{o}$$ thay vì áp dụng softmax trước.

## 3. Ví dụ Tính tay

Xét vector logit $$\mathbf{o} = [2.0, 1.0, 0.0]$$ với nhãn đúng là lớp đầu tiên (chỉ số 0). Đặt $$m = 2.0$$:

- $$o - m = [0.0, -1.0, -2.0]$$
- $$\sum_k e^{o_k - m} = 1 + e^{-1} + e^{-2} \approx 1 + 0.3679 + 0.1353 = 1.5032$$
- $$\hat{\mathbf{y}} \approx [0.6652, 0.2447, 0.0900]$$
- $$\ell = -\ln(0.6652) \approx 0.4076$$, và gradient theo logit là $$\hat{\mathbf{y}} - \mathbf{y} \approx [-0.3348, 0.2447, 0.0900]$$.

## 4. Cài đặt Gọn bằng PyTorch

```python
import torch
import torch.nn as nn

# 1. Hồi quy tuyến tính: đầu vào d=4, đầu ra 1
lin_model = nn.Linear(4, 1)
mse_loss = nn.MSELoss()

X = torch.randn(32, 4)
y_reg = X @ torch.tensor([[2.0], [-1.5], [0.5], [3.0]]) + 1.0
loss_reg = mse_loss(lin_model(X), y_reg)

# 2. Hồi quy softmax: đầu vào d=4, q=3 lớp (trả về logit thô)
clf_model = nn.Linear(4, 3)
ce_loss = nn.CrossEntropyLoss()

y_cls = torch.randint(0, 3, (32,))
logits = clf_model(X)
loss_cls = ce_loss(logits, y_cls)
```

## 5. Khả năng Tổng quát hóa của Mô hình Tuyến tính

Dù có không gian giả thuyết nhỏ, hồi quy tuyến tính và hồi quy softmax vẫn có thể quá khớp khi số chiều $$d$$ lớn hơn số mẫu $$n$$ hoặc khi các đặc trưng đa cộng tuyến. Việc bổ sung chính quy hóa $$L_2$$ (weight decay, xem Chương 09) biến nghiệm đóng của hồi quy tuyến tính thành hồi quy Ridge $$(\mathbf{X}^\top \mathbf{X} + \lambda \mathbf{I})^{-1}\mathbf{X}^\top \mathbf{y}$$, giúp ma trận luôn khả nghịch và giảm phương sai ước lượng.

## Tài liệu tham khảo

- Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. (2023). *Dive into Deep Learning*, Chương 3–4.
