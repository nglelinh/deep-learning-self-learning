---
layout: post
title: 27-02 Neural, Feature-Aware, and Sequence-Aware Recommenders
chapter: '27'
order: 3
owner: "Deep Learning Course"
lang: en
categories:
  - chapter27
---

Pure matrix factorization is restricted to bilinear interactions $$\mathbf{p}_u^\top \mathbf{q}_i$$ and ignores side features (demographics, device, timestamp, item taxonomy) as well as the order of recent interactions. The architectures below extend recommendation to nonlinear networks, rich multi-field context, and sequential user histories.

## 1. Neural Collaborative Filtering (NeuMF)

**NeuMF** (He et al., 2017) combines two parallel branches over user–item pair $$(u, i)$$ to capture both linear and nonlinear interactions:

1. **GMF (Generalized Matrix Factorization) branch:** element-wise product $$\boldsymbol{\phi}^{\text{GMF}} = \mathbf{p}_u^{\text{G}} \odot \mathbf{q}_i^{\text{G}}$$.
2. **MLP branch:** concatenates separate embeddings $$[\mathbf{p}_u^{\text{M}};\, \mathbf{q}_i^{\text{M}}]$$ through stacked linear + ReLU layers to form $$\boldsymbol{\phi}^{\text{MLP}}$$.

The two representations are concatenated and scored via

$$
\hat{y}_{ui} = \sigma\!\left(\mathbf{h}^\top [\boldsymbol{\phi}^{\text{GMF}};\, \boldsymbol{\phi}^{\text{MLP}}]\right).
$$

## 2. Factorization Machines (FM) and DeepFM

In Click-Through Rate (CTR) prediction, inputs are sparse multi-field feature vectors $$\mathbf{x} \in \mathbb{R}^d$$ (one-hot encodings of user ID, item ID, device, category, and time). A **2nd-order Factorization Machine** (Rendle, 2010) models all pairwise feature interactions via inner products of $$k$$-dimensional embeddings $$\mathbf{v}_i \in \mathbb{R}^k$$:

$$
\hat{y}_{\text{FM}}(\mathbf{x}) = w_0 + \sum_{i=1}^d w_i x_i + \sum_{i=1}^d \sum_{j=i+1}^d \langle \mathbf{v}_i, \mathbf{v}_j \rangle x_i x_j.
$$

Algebraic rearrangement reduces pairwise computation from $$O(kd^2)$$ to linear $$O(kd)$$ time:

$$
\sum_{i=1}^d \sum_{j=i+1}^d \langle \mathbf{v}_i, \mathbf{v}_j \rangle x_i x_j = \frac{1}{2}\sum_{f=1}^k \left[\left(\sum_{i=1}^d v_{i,f} x_i\right)^2 - \sum_{i=1}^d v_{i,f}^2 x_i^2\right].
$$

**DeepFM** (Guo et al., 2017) pairs an FM component (explicit 2nd-order crosses) with a deep MLP (implicit higher-order crosses) **sharing the same embedding table**, eliminating manual cross-feature engineering:

$$
\hat{y}_{\text{DeepFM}} = \sigma\!\left(\hat{y}_{\text{FM}}(\mathbf{x}) + \hat{y}_{\text{MLP}}(\mathbf{x})\right).
$$

## 3. Sequence-Aware Recommenders

Short-term intent depends heavily on a user's recent interaction sequence $$S^u = (i_1, i_2, \dots, i_L)$$:

- **Caser:** treats the $$L \times d$$ sequence embedding matrix as an image and applies horizontal filters (local sequential $$n$$-grams) and vertical filters (latent-dimension pooling).
- **GRU4Rec / SASRec:** applies a GRU or causal self-attention Transformer over $$S^u$$ to predict the next item $$i_{L+1}$$.

> **Two-Stage Industrial Architecture:** At million-item scale, cross-interaction models like NeuMF and DeepFM run only during **ranking** over a few hundred candidates. The upstream **retrieval** stage typically uses a **Two-Tower** encoder (see Section 5 of **18-01 Word Embeddings and Language Representations**) paired with Approximate Nearest Neighbor search (FAISS) to narrow millions of items to hundreds in milliseconds.

## 4. $$O(kd)$$ FM Layer and DeepFM in PyTorch

```python
import torch
import torch.nn as nn

class FactorizationMachineLayer(nn.Module):
    """Computes 2nd-order FM interactions in O(k * num_fields) time."""
    def forward(self, field_embs: torch.Tensor) -> torch.Tensor:
        # field_embs: (B, F, k)
        sum_of_squares = field_embs.pow(2).sum(dim=1)
        square_of_sum = field_embs.sum(dim=1).pow(2)
        return 0.5 * (square_of_sum - sum_of_squares).sum(dim=-1, keepdim=True)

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
        linear_term = self.bias + sum(emb(x[:, idx]) for idx, emb in enumerate(self.linear))
        field_embs = torch.stack([emb(x[:, idx]) for idx, emb in enumerate(self.embs)], dim=1)
        fm_term = self.fm(field_embs)
        mlp_term = self.mlp(field_embs.flatten(start_dim=1))
        return torch.sigmoid(linear_term + fm_term + mlp_term).squeeze(-1)
```

## References

- He, X. et al. (2017). *Neural Collaborative Filtering*. WWW.
- Rendle, S. (2010). *Factorization Machines*. ICDM.
- Guo, H. et al. (2017). *DeepFM: A Factorization-Machine based Neural Network for CTR Prediction*. IJCAI.
- Kang, W.-C., & McAuley, J. (2018). *Self-Attentive Sequential Recommendation (SASRec)*. ICDM.
