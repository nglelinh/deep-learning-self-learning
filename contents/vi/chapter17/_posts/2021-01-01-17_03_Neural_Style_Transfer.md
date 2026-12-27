---
layout: post
title: 17-03 Chuyển đổi Phong cách Ảnh (Neural Style Transfer)
chapter: '17'
order: 6
owner: "Deep Learning Course"
lang: vi
categories:
  - chapter17
---

**Chuyển đổi phong cách nơ-ron (*Neural Style Transfer*)** (Gatys và cộng sự, 2016) tổng hợp một ảnh mới $$\hat{\mathbf{X}}$$ giữ cấu trúc vật thể của ảnh nội dung $$\mathbf{X}_c$$ nhưng mang họa tiết, màu sắc và nét vẽ của ảnh phong cách $$\mathbf{X}_s$$. Khác với bài toán huấn luyện thông thường, trọng số của mạng CNN tiền huấn luyện (như VGG-19) được giữ cố định và tối ưu hóa được thực hiện **trực tiếp trên các điểm ảnh của $$\hat{\mathbf{X}}$$**.

## 1. Mất mát Nội dung (*Content Loss*)

Các tầng sâu của CNN mã hóa cấu trúc ngữ nghĩa toàn cục của ảnh. Gọi $$\mathbf{F}^{(\ell)}(\mathbf{X}) \in \mathbb{R}^{C_\ell \times M_\ell}$$ là bản đồ đặc trưng đã trải phẳng theo không gian ($$M_\ell = H_\ell W_\ell$$) tại tầng $$\ell$$. Mất mát nội dung đo sai khác bình phương giữa đặc trưng của ảnh tổng hợp và ảnh nội dung:

$$
\mathcal{L}_{\text{content}}(\hat{\mathbf{X}}, \mathbf{X}_c) = \frac{1}{C_\ell M_\ell} \Vert \mathbf{F}^{(\ell)}(\hat{\mathbf{X}}) - \mathbf{F}^{(\ell)}(\mathbf{X}_c) \Vert_F^2.
$$

## 2. Ma trận Gram và Mất mát Phong cách (*Style Loss*)

Phong cách thị giác (họa tiết, tương quan màu, đường nét) không phụ thuộc vào vị trí chính xác của từng vật thể mà nằm ở **tương quan thống kê giữa các kênh đặc trưng** trên nhiều tầng từ nông đến sâu. Với bản đồ đặc trưng $$\mathbf{F}^{(\ell)} \in \mathbb{R}^{C_\ell \times M_\ell}$$, **ma trận Gram** chuẩn hóa được định nghĩa là:

$$
\mathbf{G}^{(\ell)}(\mathbf{X}) = \frac{1}{C_\ell M_\ell} \mathbf{F}^{(\ell)}(\mathbf{X})\, \mathbf{F}^{(\ell)}(\mathbf{X})^\top \in \mathbb{R}^{C_\ell \times C_\ell}.
$$

Phần tử $$G_{ij}^{(\ell)}$$ là tích vô hướng trung bình giữa kênh $$i$$ và kênh $$j$$, loại bỏ thông tin tọa độ không gian nhưng giữ lại cấu trúc kết cấu. Mất mát phong cách trên tập tầng $$\mathcal{S}$$ là:

$$
\mathcal{L}_{\text{style}}(\hat{\mathbf{X}}, \mathbf{X}_s) = \sum_{\ell \in \mathcal{S}} w_\ell \Vert \mathbf{G}^{(\ell)}(\hat{\mathbf{X}}) - \mathbf{G}^{(\ell)}(\mathbf{X}_s) \Vert_F^2.
$$

## 3. Khử nhiễu bằng Tổng Biến thiên (*Total Variation Loss*)

Ảnh tối ưu trực tiếp trên từng điểm ảnh dễ xuất hiện nhiễu tần số cao. Bổ sung số hạng chính quy hóa **Total Variation (TV)** giúp làm mượt các điểm ảnh kề nhau:

$$
\mathcal{L}_{\text{tv}}(\hat{\mathbf{X}}) = \frac{1}{2}\sum_{i,j} \left( \vert \hat{X}_{i, j+1} - \hat{X}_{i,j} \vert + \vert \hat{X}_{i+1, j} - \hat{X}_{i,j} \vert \right).
$$

Hàm mục tiêu tổng hợp với các trọng số cân bằng $$\alpha, \beta, \gamma$$ là:

$$
\mathcal{L}(\hat{\mathbf{X}}) = \alpha \mathcal{L}_{\text{content}} + \beta \mathcal{L}_{\text{style}} + \gamma \mathcal{L}_{\text{tv}}.
$$

## 4. Cài đặt Ma trận Gram và Hàm Mất mát trong PyTorch

```python
import torch
import torch.nn.functional as F

def gram_matrix(feat: torch.Tensor) -> torch.Tensor:
    """feat có kích thước (1, C, H, W) -> trả về ma trận Gram chuẩn hóa (C, C)."""
    _, c, h, w = feat.shape
    f = feat.view(c, h * w)
    return (f @ f.t()) / (c * h * w)

def tv_loss(img: torch.Tensor) -> torch.Tensor:
    return 0.5 * (
        torch.abs(img[:, :, 1:, :] - img[:, :, :-1, :]).mean()
        + torch.abs(img[:, :, :, 1:] - img[:, :, :, :-1]).mean()
    )

def style_transfer_loss(gen_feats, content_feats, style_grams, alpha=1.0, beta=1e3, gamma=10.0, gen_img=None):
    c_loss = sum(F.mse_loss(g, c) for g, c in zip(gen_feats["content"], content_feats))
    s_loss = sum(F.mse_loss(gram_matrix(g), sg) for g, sg in zip(gen_feats["style"], style_grams))
    return alpha * c_loss + beta * s_loss + gamma * tv_loss(gen_img)
```

## Tài liệu tham khảo

- Gatys, L. A., Ecker, A. S., & Bethge, M. (2016). *Image Style Transfer Using Convolutional Neural Networks*. CVPR.
- Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. (2023). *Dive into Deep Learning*, Mục 14.12.
