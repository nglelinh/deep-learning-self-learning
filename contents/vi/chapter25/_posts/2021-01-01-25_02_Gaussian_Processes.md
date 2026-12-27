---
layout: post
title: 25-02 Quá trình Gauss (Gaussian Processes)
chapter: '25'
order: 3
owner: "Deep Learning Course"
lang: vi
categories:
  - chapter25
---

**Quá trình Gauss (*Gaussian Process — GP*)** là mô hình phi tham số đặt trực tiếp phân phối xác suất lên không gian các hàm số, cho phép định lượng chính xác độ bất định dự đoán theo công thức giải tích đóng và có mối liên hệ chặt chẽ với mạng nơ-ron độ rộng vô hạn.

## 1. Định nghĩa và Tiên nghiệm Quá trình Gauss

Một hàm ngẫu nhiên $$f: \mathcal{X} \to \mathbb{R}$$ tuân theo **Quá trình Gauss**, ký hiệu $$f(\mathbf{x}) \sim \mathcal{GP}(m(\mathbf{x}), k(\mathbf{x}, \mathbf{x}'))$$, nếu với mọi tập hữu hạn các điểm $$\{\mathbf{x}_1, \dots, \mathbf{x}_n\} \subset \mathcal{X}$$, vector giá trị $$\mathbf{f} = (f(\mathbf{x}_1), \dots, f(\mathbf{x}_n))^\top$$ tuân theo phân phối chuẩn đa biến:

$$
\mathbf{f} \sim \mathcal{N}(\mathbf{m}, \mathbf{K}), \qquad m_i = m(\mathbf{x}_i), \quad K_{ij} = k(\mathbf{x}_i, \mathbf{x}_j),
$$

trong đó $$m(\mathbf{x})$$ là **hàm kỳ vọng** (thường lấy $$m(\mathbf{x}) = 0$$ sau khi chuẩn hóa dữ liệu) và $$k(\mathbf{x}, \mathbf{x}')$$ là **hàm nhân hiệp phương sai (*covariance kernel*)** đối xứng, nửa xác định dương.

### Các Hàm nhân Phổ biến

| Hàm nhân | Công thức $$k(\mathbf{x}, \mathbf{x}')$$ | Tính chất mẫu hàm |
| :--- | :--- | :--- |
| RBF (Squared Exponential) | $$\sigma_f^2 \exp\!\left(-\frac{\Vert \mathbf{x} - \mathbf{x}'\Vert_2^2}{2\ell^2}\right)$$ | Khả vi vô hạn lần, rất trơn |
| Matérn-$$3/2$$ | $$\sigma_f^2 \left(1 + \frac{\sqrt{3}\,r}{\ell}\right)\exp\!\left(-\frac{\sqrt{3}\,r}{\ell}\right)$$ với $$r = \Vert \mathbf{x}-\mathbf{x}'\Vert_2$$ | Khả vi 1 lần, phù hợp dữ liệu vật lý |
| Tuần hoàn (*Periodic*) | $$\sigma_f^2 \exp\!\left(-\frac{2\sin^2(\pi \vert x - x'\vert / p)}{\ell^2}\right)$$ | Biểu diễn tín hiệu lặp theo chu kỳ $$p$$ |

Trong đó $$\ell$$ là độ dài tương quan (*lengthscale*) và $$\sigma_f^2$$ là biên độ tín hiệu (*signal variance*).

## 2. Suy luận Hậu nghiệm Chính xác cho Hồi quy GP

Giả sử quan sát dữ liệu có nhiễu Gaussian độc lập $$y_i = f(\mathbf{x}_i) + \varepsilon_i$$ với $$\varepsilon_i \sim \mathcal{N}(0, \sigma_n^2)$$. Tại tập điểm kiểm thử $$\mathbf{X}_*$$, phân phối đồng thời giữa $$\mathbf{y}$$ và $$\mathbf{f}_*$$ là phân phối chuẩn đa biến:

$$
\begin{bmatrix} \mathbf{y} \\ \mathbf{f}_* \end{bmatrix} \sim \mathcal{N}\!\left(\mathbf{0}, \begin{bmatrix} \mathbf{K} + \sigma_n^2 \mathbf{I} & \mathbf{K}_* \\ \mathbf{K}_*^\top & \mathbf{K}_{**} \end{bmatrix}\right),
$$

với $$\mathbf{K} = k(\mathbf{X}, \mathbf{X})$$, $$\mathbf{K}_* = k(\mathbf{X}, \mathbf{X}_*)$$, $$\mathbf{K}_{**} = k(\mathbf{X}_*, \mathbf{X}_*)$$. Lấy điều kiện theo $$\mathbf{y}$$ thu được phân phối hậu nghiệm $$\mathbf{f}_* \mid \mathbf{X}, \mathbf{y}, \mathbf{X}_* \sim \mathcal{N}(\boldsymbol{\mu}_*, \boldsymbol{\Sigma}_*)$$ có dạng đóng:

$$
\boldsymbol{\mu}_* = \mathbf{K}_*^\top (\mathbf{K} + \sigma_n^2 \mathbf{I})^{-1}\mathbf{y}, \qquad \boldsymbol{\Sigma}_* = \mathbf{K}_{**} - \mathbf{K}_*^\top (\mathbf{K} + \sigma_n^2 \mathbf{I})^{-1}\mathbf{K}_*.
$$

Phương sai dự đoán nhỏ tại gần các điểm đã quan sát và tăng dần về phương sai tiên nghiệm $$\sigma_f^2$$ khi rời xa miền dữ liệu.

## 3. Học Siêu tham số Nhân bằng Log-Marginal Likelihood

Các siêu tham số $$\boldsymbol{\theta} = (\ell, \sigma_f, \sigma_n)$$ được ước lượng bằng cách cực đại hóa **log-hợp lý biên (*log marginal likelihood*)**:

$$
\ln p(\mathbf{y} \mid \mathbf{X}, \boldsymbol{\theta}) = -\frac{1}{2}\mathbf{y}^\top \mathbf{K}_y^{-1}\mathbf{y} - \frac{1}{2}\ln\vert \mathbf{K}_y\vert - \frac{n}{2}\ln(2\pi), \qquad \mathbf{K}_y = \mathbf{K} + \sigma_n^2 \mathbf{I}.
$$

Số hạng thứ nhất đo độ khớp dữ liệu, số hạng thứ hai phạt độ phức tạp của mô hình (nguyên lý *Occam's razor* tự động).

**Độ phức tạp tính toán:** phân rã Cholesky của $$\mathbf{K}_y$$ tốn $$O(n^3)$$ thời gian và $$O(n^2)$$ bộ nhớ, nên GP chính xác phù hợp cho $$n \lesssim 10^4$$ (ví dụ tối ưu siêu tham số Bayes ở Chương 03); với $$n$$ lớn hơn cần dùng GP thưa (*inducing points*).

## 4. Liên hệ giữa Quá trình Gauss và Mạng Nơ-ron (NNGP)

Neal (1996) và Lee cùng cộng sự (2018) chứng minh rằng một mạng nơ-ron nhiều tầng có trọng số khởi tạo độc lập phân phối chuẩn có tỷ lệ $$1/\sqrt{d_{\text{in}}}$$ sẽ hội tụ về một **Quá trình Gauss (Neural Network Gaussian Process — NNGP)** khi độ rộng các tầng ẩn tiến ra vô cùng. Nhờ đó, GP cung cấp công cụ giải tích để nghiên cứu khả năng tổng quát hóa và động học huấn luyện (liên hệ với *Neural Tangent Kernel — NTK*) của mạng sâu.

## 5. Cài đặt Hồi quy GP Chính xác bằng PyTorch

```python
import torch

def rbf_kernel(x1: torch.Tensor, x2: torch.Tensor, lengthscale: float = 1.0, variance: float = 1.0) -> torch.Tensor:
    dist_sq = torch.cdist(x1, x2).pow(2)
    return variance * torch.exp(-0.5 * dist_sq / (lengthscale ** 2))

def gp_predict(X_train, y_train, X_test, lengthscale=1.0, variance=1.0, noise_var=1e-2):
    K = rbf_kernel(X_train, X_train, lengthscale, variance)
    K_y = K + noise_var * torch.eye(len(X_train), dtype=X_train.dtype)
    K_s = rbf_kernel(X_train, X_test, lengthscale, variance)
    K_ss = rbf_kernel(X_test, X_test, lengthscale, variance)

    L = torch.linalg.cholesky(K_y)
    alpha = torch.cholesky_solve(y_train.unsqueeze(-1), L).squeeze(-1)
    mu = K_s.t() @ alpha
    v = torch.linalg.solve_triangular(L, K_s, upper=False)
    cov = K_ss - v.t() @ v
    return mu, cov.diag().clamp_min(1e-9)
```

## Tài liệu tham khảo

- Rasmussen, C. E., & Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning*. MIT Press.
- Lee, J. et al. (2018). *Deep Neural Networks as Gaussian Processes*. ICLR.
- Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. (2023). *Dive into Deep Learning*, Chương 18.
