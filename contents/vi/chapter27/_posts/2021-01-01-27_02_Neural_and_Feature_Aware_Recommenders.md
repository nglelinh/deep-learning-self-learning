---
layout: post
title: 27-02 Mô hình Gợi ý Nơ-ron, Factorization Machines và Gợi ý theo Chuỗi
chapter: '27'
order: 3
owner: "Deep Learning Course"
lang: vi
categories:
  - chapter27
---

Phân rã ma trận thuần túy bị giới hạn bởi tương tác song tuyến tính $$\mathbf{p}_u^\top \mathbf{q}_i$$ và không khai thác được thông tin ngữ cảnh (tuổi, thiết bị, khung giờ, danh mục sản phẩm) hay thứ tự hành vi gần nhất. Các kiến trúc dưới đây mở rộng hệ gợi ý sang mạng nơ-ron sâu và dữ liệu nhiều trường đặc trưng.

## 1. Neural Collaborative Filtering (NeuMF)

**NeuMF** (He và cộng sự, 2017) kết hợp hai nhánh song song trên cặp $$(u, i)$$ để nắm bắt đồng thời tương tác tuyến tính và phi tuyến:

1. **Nhánh GMF (*Generalized Matrix Factorization*):** tính tích Hadamard theo phần tử $$\boldsymbol{\phi}^{\text{GMF}} = \mathbf{p}_u^{\text{G}} \odot \mathbf{q}_i^{\text{G}}$$.
2. **Nhánh MLP:** ghép nối vector nhúng $$[\mathbf{p}_u^{\text{M}};\, \mathbf{q}_i^{\text{M}}]$$ và đưa qua nhiều tầng tuyến tính + ReLU tạo $$\boldsymbol{\phi}^{\text{MLP}}$$.

Đầu ra ghép nối hai nhánh qua một tầng tuyến tính:

$$
\hat{y}_{ui} = \sigma\!\left(\mathbf{h}^\top [\boldsymbol{\phi}^{\text{GMF}};\, \boldsymbol{\phi}^{\text{MLP}}]\right).
$$

## 2. Máy Phân rã (*Factorization Machines — FM*) và DeepFM

Trong bài toán dự đoán tỷ lệ nhấp (*Click-Through Rate — CTR*), đầu vào là vector đặc trưng nhiều trường rất thưa $$\mathbf{x} \in \mathbb{R}^d$$ (mã hóa one-hot cho ID người dùng, ID sản phẩm, giới tính, thiết bị, thời điểm). **Factorization Machine bậc 2** (Rendle, 2010) mô hình hóa mọi tương tác cặp giữa các đặc trưng bằng tích vô hướng của các vector nhúng chiều $$k$$ ($$\mathbf{v}_i \in \mathbb{R}^k$$):

$$
\hat{y}_{\text{FM}}(\mathbf{x}) = w_0 + \sum_{i=1}^d w_i x_i + \sum_{i=1}^d \sum_{j=i+1}^d \langle \mathbf{v}_i, \mathbf{v}_j \rangle x_i x_j.
$$

Nhờ biến đổi đại số, số hạng tương tác cặp tính được trong thời gian tuyến tính $$O(kd)$$ thay vì $$O(kd^2)$$:

$$
\sum_{i=1}^d \sum_{j=i+1}^d \langle \mathbf{v}_i, \mathbf{v}_j \rangle x_i x_j = \frac{1}{2}\sum_{f=1}^k \left[\left(\sum_{i=1}^d v_{i,f} x_i\right)^2 - \sum_{i=1}^d v_{i,f}^2 x_i^2\right].
$$

**DeepFM** (Guo và cộng sự, 2017) kết hợp trực tiếp nhánh FM (tương tác bậc 2 tường minh) với một nhánh MLP sâu (tương tác bậc cao ngầm) **dùng chung cùng một tầng nhúng đặc trưng**, loại bỏ hoàn toàn bước tạo đặc trưng chéo thủ công:

$$
\hat{y}_{\text{DeepFM}} = \sigma\!\left(\hat{y}_{\text{FM}}(\mathbf{x}) + \hat{y}_{\text{MLP}}(\mathbf{x})\right).
$$

## 3. Hệ thống Gợi ý theo Chuỗi (*Sequence-Aware Recommenders*)

Sở thích ngắn hạn của người dùng phụ thuộc mạnh vào chuỗi các mục vừa tương tác $$S^u = (i_1, i_2, \dots, i_L)$$. Thay vì chỉ học một vector tĩnh $$\mathbf{p}_u$$:

- **Caser (CNN 2D trên chuỗi nhúng):** áp dụng bộ lọc tích chập ngang (nắm bắt mẫu $$n$$-gram liên tiếp) và dọc (tổng hợp theo từng chiều ẩn) trên ma trận nhúng $$L \times d$$ của $$L$$ mục gần nhất.
- **GRU4Rec / SASRec:** dùng GRU hoặc Transformer tự chú ý nhân quả (*causal self-attention*) để dự đoán mục tiếp theo $$i_{L+1}$$ từ lịch sử hành vi.

> **Kiến trúc Hai giai đoạn trong Thực tế:** Với kho hàng triệu mục, các mô hình tương tác chéo nặng như NeuMF hay DeepFM chỉ chạy ở giai đoạn **xếp hạng (*ranking*)** trên vài trăm ứng viên. Giai đoạn **truy hồi (*retrieval*)** phía trước thường dùng kiến trúc **Two-Tower** (xem Mục 5 của bài **18-01 Nhúng Từ và Biểu diễn Ngôn ngữ**) kết hợp tìm kiếm láng giềng gần nhất xấp xỉ (ANN / FAISS) để lọc nhanh từ hàng triệu mục xuống vài trăm mục trong vài mili-giây.

## 4. Cài đặt Tầng Tương tác FM $$O(kd)$$ trong PyTorch

```python
import torch
import torch.nn as nn

class FactorizationMachineLayer(nn.Module):
    """Tính tương tác cặp bậc 2 của FM trong thời gian tuyến tính O(k * số trường)."""
    def forward(self, field_embs: torch.Tensor) -> torch.Tensor:
        # field_embs: (B, F, k) — mỗi trường đã được ánh xạ sang vector chiều k
        sum_of_squares = field_embs.pow(2).sum(dim=1)        # (B, k)
        square_of_sum = field_embs.sum(dim=1).pow(2)         # (B, k)
        return 0.5 * (square_of_sum - sum_of_squares).sum(dim=-1, keepdim=True)  # (B, 1)

class DeepFM(nn.Module):
    def __init__(self, field_dims: list[int], embed_dim: int = 16, mlp_dims=(64, 32)):
        super().__init__()
        self.num_fields = len(field_dims)
        self.linear = nn.ModuleList([nn.Embedding(dim, 1) for dim in field_dims])
        self.embs = nn.ModuleList([nn.Embedding(dim, embed_dim) for dim in field_dims])
        self.bias = nn.Parameter(torch.zeros(1))
        self.fm = FactorizationMachineLayer()

        layers = []
        in_dim = self.num_fields * embed_dim
        for h in mlp_dims:
            layers += [nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(0.2)]
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, F) chứa chỉ số từng trường hạng mục
        linear_term = self.bias + sum(emb(x[:, idx]) for idx, emb in enumerate(self.linear))
        field_embs = torch.stack([emb(x[:, idx]) for idx, emb in enumerate(self.embs)], dim=1)
        fm_term = self.fm(field_embs)
        mlp_term = self.mlp(field_embs.flatten(start_dim=1))
        return torch.sigmoid(linear_term + fm_term + mlp_term).squeeze(-1)
```

## Tài liệu tham khảo

- He, X. et al. (2017). *Neural Collaborative Filtering*. WWW.
- Rendle, S. (2010). *Factorization Machines*. ICDM.
- Guo, H. et al. (2017). *DeepFM: A Factorization-Machine based Neural Network for CTR Prediction*. IJCAI.
- Kang, W.-C., & McAuley, J. (2018). *Self-Attentive Sequential Recommendation (SASRec)*. ICDM.
