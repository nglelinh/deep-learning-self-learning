---
layout: post
title: 15-02 Môi trường Triển khai và Dịch chuyển Phân phối (Distribution Shift)
chapter: '15'
order: 5
owner: "Deep Learning Course"
lang: vi
categories:
  - chapter15
---

Giả thiết độc lập và cùng phân phối (i.i.d.) cho rằng dữ liệu huấn luyện $$p(x, y)$$ và dữ liệu triển khai $$q(x, y)$$ tuân theo cùng một phân phối xác suất. Trong thực tế, phân phối dữ liệu thường biến đổi theo thời gian, địa lý, thiết bị thu thập hoặc vòng phản hồi từ chính mô hình — hiện tượng gọi là **dịch chuyển phân phối (*distribution shift*)**.

## 1. Phân loại Ba Dạng Dịch chuyển Phân phối

Phân rã phân phối đồng thời theo hai cách $$p(x, y) = p(y \mid x)p(x) = p(x \mid y)p(y)$$ cho ba kịch bản dịch chuyển cơ bản:

| Loại dịch chuyển | Đại lượng thay đổi | Đại lượng bất biến | Ví dụ thực tế |
| :--- | :--- | :--- | :--- |
| **Covariate Shift** | $$q(x) \neq p(x)$$ | $$q(y \mid x) = p(y \mid x)$$ | Huấn luyện nhận dạng động vật trên ảnh chụp thật, kiểm thử trên tranh vẽ |
| **Label Shift** | $$q(y) \neq p(y)$$ | $$q(x \mid y) = p(x \mid y)$$ | Tỷ lệ bệnh cúm tăng đột biến theo mùa nhưng triệu chứng $$p(x \mid y)$$ không đổi |
| **Concept Shift** | $$q(y \mid x) \neq p(y \mid x)$$ | Có thể $$q(x) = p(x)$$ | Định nghĩa "tin rác" hoặc thị hiếu người dùng thay đổi theo thời gian |

## 2. Hiệu chỉnh Covariate Shift bằng Tái trọng số Quan trọng (*Importance Weighting*)

Khi $$q(y \mid x) = p(y \mid x)$$ nhưng $$q(x) \neq p(x)$$, kỳ vọng mất mát trên phân phối đích $$q$$ có thể viết lại thành kỳ vọng có trọng số trên phân phối nguồn $$p$$ (với điều kiện hỗ trợ của $$q$$ nằm trong hỗ trợ của $$p$$):

$$
\mathbb{E}_{(x,y) \sim q}[\ell(f(x), y)] = \int \ell(f(x), y)\, q(x)\, p(y \mid x)\, dx\, dy = \mathbb{E}_{(x,y) \sim p}\!\left[\beta(x)\,\ell(f(x), y)\right],
$$

trong đó hệ số quan trọng là tỷ số mật độ:

$$
\beta(x) = \frac{q(x)}{p(x)}.
$$

### Ước lượng $$\beta(x)$$ bằng Bộ phân loại Miền
Ta không cần ước lượng riêng hai mật độ nhiều chiều $$p(x)$$ và $$q(x)$$. Thay vào đó, gán nhãn $$z = +1$$ cho mẫu từ tập đích $$q$$ (không cần nhãn $$y$$) và $$z = -1$$ cho mẫu từ tập nguồn $$p$$ với số lượng cân bằng, rồi huấn luyện bộ phân loại hồi quy logistic $$h(x)$$ ước lượng $$P(z = 1 \mid x) = \sigma(h(x))$$. Theo định lý Bayes:

$$
\beta(x) = \frac{q(x)}{p(x)} = \frac{P(z = 1 \mid x)}{P(z = -1 \mid x)} = \exp(h(x)).
$$

Trong thực hành, cắt chặn $$\beta_i = \min(\exp(h(x_i)), c)$$ (với ngưỡng $$c$$) để tránh một vài mẫu có trọng số quá lớn làm bùng nổ phương sai gradient.

## 3. Hiệu chỉnh Label Shift

Khi $$q(x \mid y) = p(x \mid y)$$ nhưng phân phối nhãn đích $$q(y)$$ khác $$p(y)$$, đặt vector tỷ lệ lớp $$\mathbf{w}$$ với $$w_k = q(y = k) / p(y = k)$$. Gọi $$\mathbf{C} \in \mathbb{R}^{K \times K}$$ là ma trận nhầm lẫn chuẩn hóa của bộ phân loại $$\hat{f}$$ trên tập kiểm định nguồn ($$C_{ij} = p(\hat{f}(x) = i, y = j)$$) và $$\boldsymbol{\mu}_q$$ là vector tần suất dự đoán trên tập đích không nhãn ($$\mu_{q, i} = q(\hat{f}(x) = i)$$). Ta có hệ tuyến tính:

$$
\mathbf{C}\mathbf{w} = \boldsymbol{\mu}_q \implies \hat{\mathbf{w}} = \mathbf{C}^{-1}\boldsymbol{\mu}_q
$$

(hoặc giải bình phương tối thiểu có ràng buộc $$\mathbf{w} \ge \mathbf{0}$$). Sau khi có $$\hat{w}_k$$, ta huấn luyện lại mô hình với mất mát có trọng số theo lớp $$\hat{w}_{y_i}\ell(f(x_i), y_i)$$.

## 4. Xử lý Concept Shift

Khi chính quy luật $$p(y \mid x)$$ thay đổi, tái trọng số mẫu cũ không còn đủ vì nhãn cũ đã lỗi thời. Biện pháp thực tế gồm:

- **Giám sát liên tục (*drift monitoring*):** theo dõi mất mát thực tế và phân phối dự đoán theo cửa sổ trượt.
- **Huấn luyện lại định kỳ (*periodic retraining*) hoặc cập nhật trực tuyến:** gán trọng số suy giảm theo thời gian cho dữ liệu cũ và ưu tiên dữ liệu mới có nhãn.

## 5. Mã Minh họa Hiệu chỉnh Covariate Shift

```python
import torch
import torch.nn as nn

def estimate_importance_weights(X_src: torch.Tensor, X_tgt: torch.Tensor, clip_max: float = 10.0) -> torch.Tensor:
    """Ước lượng beta(x) = q(x)/p(x) bằng bộ phân loại miền tuyến tính."""
    n_src, n_tgt = len(X_src), len(X_tgt)
    X_dom = torch.cat([X_src, X_tgt], dim=0)
    z_dom = torch.cat([torch.zeros(n_src), torch.ones(n_tgt)], dim=0)

    clf = nn.Linear(X_src.shape[1], 1)
    opt = torch.optim.Adam(clf.parameters(), lr=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()

    for _ in range(200):
        opt.zero_grad()
        loss = loss_fn(clf(X_dom).squeeze(-1), z_dom)
        loss.backward()
        opt.step()

    with torch.no_grad():
        logits_src = clf(X_src).squeeze(-1)
        # Điều chỉnh tỷ lệ mẫu n_src / n_tgt
        beta = torch.exp(logits_src) * (n_src / n_tgt)
        return torch.clamp(beta, max=clip_max)
```

## Tài liệu tham khảo

- Shimodaira, H. (2000). *Improving predictive inference under covariate shift by weighting the log-likelihood function*. Journal of Statistical Planning and Inference.
- Lipton, Z. C., Wang, Y.-X., & Smola, A. J. (2018). *Detecting and Correcting for Label Shift with Black Box Predictors*. ICML.
- Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. (2023). *Dive into Deep Learning*, Mục 4.7.
