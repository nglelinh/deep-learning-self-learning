---
layout: post
title: 27-01 Lọc Cộng tác, Phân rã Ma trận, AutoRec và Xếp hạng BPR
chapter: '27'
order: 2
owner: "Deep Learning Course"
lang: vi
categories:
  - chapter27
---

Lọc cộng tác (*collaborative filtering*) dự đoán sở thích của người dùng chỉ dựa trên lịch sử tương tác trong ma trận thưa $$\mathbf{R} \in \mathbb{R}^{\vert\mathcal{U}\vert \times \vert\mathcal{I}\vert}$$, không yêu cầu trích xuất đặc trưng nội dung của từng mục.

## 1. Phân rã Ma trận (*Matrix Factorization — MF*)

Mỗi người dùng $$u$$ và mỗi mục $$i$$ được biểu diễn bằng một vector nhân tử ẩn chiều $$k$$ ($$\mathbf{p}_u, \mathbf{q}_i \in \mathbb{R}^k$$) cùng hệ số lệch $$b_u, b_i$$ và trung bình toàn cục $$\mu$$:

$$
\hat{R}_{ui} = \mu + b_u + b_i + \mathbf{p}_u^\top \mathbf{q}_i.
$$

Trên tập các cặp đã quan sát $$\mathcal{K} = \{(u, i)\}$$, hàm mục tiêu bình phương tối thiểu có chính quy hóa $$L_2$$ là:

$$
\min_{\mathbf{P}, \mathbf{Q}, \mathbf{b}} \sum_{(u, i) \in \mathcal{K}} \left(R_{ui} - \hat{R}_{ui}\right)^2 + \lambda \left(\Vert \mathbf{P}\Vert_F^2 + \Vert \mathbf{Q}\Vert_F^2 + \Vert \mathbf{b}_u\Vert_2^2 + \Vert \mathbf{b}_i\Vert_2^2\right).
$$

Hàm mục tiêu này được tối ưu bằng SGD trên từng cặp $$(u, i) \in \mathcal{K}$$ hoặc bằng phương pháp bình phương tối thiểu luân phiên (*Alternating Least Squares — ALS*), trong đó cố định $$\mathbf{P}$$ thì bài toán theo $$\mathbf{Q}$$ là lồi bậc hai và ngược lại.

## 2. AutoRec: Dự đoán Điểm đánh giá bằng Autoencoder

**AutoRec** (Sedhain và cộng sự, 2015) thay phép tích vô hướng tuyến tính của MF bằng một autoencoder phi tuyến một tầng ẩn. Ở phiên bản theo mục (*I-AutoRec*), đầu vào là cột đánh giá thưa $$\mathbf{r}^{(i)} \in \mathbb{R}^{\vert\mathcal{U}\vert}$$ của mục $$i$$:

$$
h(\mathbf{r}^{(i)}) = f\!\left(\mathbf{W} \cdot g(\mathbf{V}\mathbf{r}^{(i)} + \boldsymbol{\mu}) + \mathbf{b}\right).
$$

Khi tính mất mát tái tạo và lan truyền ngược, chỉ tính sai số và cập nhật gradient trên **các phần tử đã được quan sát** (ký hiệu $$\Vert \cdot \Vert_{\mathcal{O}}^2$$), tránh việc ép các ô chưa đánh giá về $$0$$:

$$
\min_{\mathbf{W}, \mathbf{V}, \boldsymbol{\mu}, \mathbf{b}} \sum_{i=1}^{\vert\mathcal{I}\vert} \Vert \mathbf{r}^{(i)} - h(\mathbf{r}^{(i)})\Vert_{\mathcal{O}}^2 + \frac{\lambda}{2}\left(\Vert \mathbf{W}\Vert_F^2 + \Vert \mathbf{V}\Vert_F^2\right).
$$

## 3. Xếp hạng Cá nhân hóa với Phản hồi Ngầm (BPR)

Trong thực tế, mục tiêu của hệ gợi ý không phải dự đoán chính xác điểm số mà là **xếp hạng đúng thứ tự top-$$K$$** trên dữ liệu phản hồi ngầm. **Bayesian Personalized Ranking (BPR)** (Rendle và cộng sự, 2009) xây dựng các bộ ba $$(u, i, j)$$ trong đó người dùng $$u$$ đã tương tác với mục dương $$i$$ và chưa tương tác với mục âm lấy mẫu ngẫu nhiên $$j$$.

BPR giả thiết mục dương $$i$$ phải có điểm dự đoán cao hơn mục âm $$j$$ ($$\hat{y}_{uij} = \hat{y}_{ui} - \hat{y}_{uj} > 0$$) và tối thiểu hóa âm log-hậu nghiệm:

$$
\mathcal{L}_{\text{BPR}} = -\sum_{(u, i, j) \in \mathcal{D}_S} \ln \sigma(\hat{y}_{ui} - \hat{y}_{uj}) + \lambda \Vert \Theta \Vert_2^2,
$$

trong đó $$\sigma(z) = (1 + e^{-z})^{-1}$$. Tối ưu BPR tương đương xấp xỉ khả vi cho việc cực đại hóa chỉ số **AUC** xếp hạng theo từng người dùng.

## 4. Cài đặt Matrix Factorization với Mất mát BPR trong PyTorch

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class MFRecommender(nn.Module):
    def __init__(self, num_users: int, num_items: int, num_factors: int = 32):
        super().__init__()
        self.user_emb = nn.Embedding(num_users, num_factors)
        self.item_emb = nn.Embedding(num_items, num_factors)
        self.user_bias = nn.Embedding(num_users, 1)
        self.item_bias = nn.Embedding(num_items, 1)

    def forward(self, u: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
        dot = (self.user_emb(u) * self.item_emb(i)).sum(dim=-1)
        return dot + self.user_bias(u).squeeze(-1) + self.item_bias(i).squeeze(-1)

def bpr_loss(pos_scores: torch.Tensor, neg_scores: torch.Tensor) -> torch.Tensor:
    return -F.logsigmoid(pos_scores - neg_scores).mean()
```

## Tài liệu tham khảo

- Koren, Y., Bell, R., & Volinsky, C. (2009). *Matrix Factorization Techniques for Recommender Systems*. IEEE Computer.
- Sedhain, S. et al. (2015). *AutoRec: Autoencoders Meet Collaborative Filtering*. WWW.
- Rendle, S. et al. (2009). *BPR: Bayesian Personalized Ranking from Implicit Feedback*. UAI.
