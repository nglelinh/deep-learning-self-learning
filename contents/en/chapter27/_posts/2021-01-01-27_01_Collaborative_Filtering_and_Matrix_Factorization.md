---
layout: post
title: 27-01 Collaborative Filtering, Matrix Factorization, AutoRec, and BPR
chapter: '27'
order: 2
owner: "Deep Learning Course"
lang: en
categories:
  - chapter27
---

Collaborative filtering predicts user preferences solely from historical interactions in a sparse user–item matrix $$\mathbf{R} \in \mathbb{R}^{\vert\mathcal{U}\vert \times \vert\mathcal{I}\vert}$$, without requiring item content features.

## 1. Matrix Factorization (MF)

Each user $$u$$ and item $$i$$ is assigned a $$k$$-dimensional latent vector ($$\mathbf{p}_u, \mathbf{q}_i \in \mathbb{R}^k$$) alongside scalar biases $$b_u, b_i$$ and global mean $$\mu$$:

$$
\hat{R}_{ui} = \mu + b_u + b_i + \mathbf{p}_u^\top \mathbf{q}_i.
$$

Over observed pairs $$\mathcal{K} = \{(u, i)\}$$, regularized squared error minimization solves

$$
\min_{\mathbf{P}, \mathbf{Q}, \mathbf{b}} \sum_{(u, i) \in \mathcal{K}} \left(R_{ui} - \hat{R}_{ui}\right)^2 + \lambda\left(\Vert \mathbf{P}\Vert_F^2 + \Vert \mathbf{Q}\Vert_F^2 + \Vert \mathbf{b}_u\Vert_2^2 + \Vert \mathbf{b}_i\Vert_2^2\right),
$$

optimized via SGD over observed entries or Alternating Least Squares (ALS), which alternates solving convex quadratic subproblems for $$\mathbf{P}$$ and $$\mathbf{Q}$$.

## 2. AutoRec: Rating Prediction with Autoencoders

**AutoRec** (Sedhain et al., 2015) replaces MF's linear inner product with a nonlinear single-hidden-layer autoencoder. In item-based AutoRec (*I-AutoRec*), the input is the sparse rating vector $$\mathbf{r}^{(i)} \in \mathbb{R}^{\vert\mathcal{U}\vert}$$ of item $$i$$:

$$
h(\mathbf{r}^{(i)}) = f\!\left(\mathbf{W} \cdot g(\mathbf{V}\mathbf{r}^{(i)} + \boldsymbol{\mu}) + \mathbf{b}\right).
$$

Reconstruction error and gradient updates are restricted strictly to **observed entries** (denoted $$\Vert \cdot \Vert_{\mathcal{O}}^2$$) so unobserved items are not forced toward zero:

$$
\min_{\mathbf{W}, \mathbf{V}, \boldsymbol{\mu}, \mathbf{b}} \sum_{i=1}^{\vert\mathcal{I}\vert} \Vert \mathbf{r}^{(i)} - h(\mathbf{r}^{(i)})\Vert_{\mathcal{O}}^2 + \frac{\lambda}{2}\left(\Vert \mathbf{W}\Vert_F^2 + \Vert \mathbf{V}\Vert_F^2\right).
$$

## 3. Personalized Ranking for Implicit Feedback (BPR)

Production recommenders care about **top-$$K$$ ranking quality** over implicit feedback rather than rating RMSE. **Bayesian Personalized Ranking (BPR)** (Rendle et al., 2009) constructs triplets $$(u, i, j)$$ where user $$u$$ interacted with positive item $$i$$ and did not interact with sampled negative item $$j$$.

Assuming $$i$$ should rank above $$j$$ ($$\hat{y}_{ui} > \hat{y}_{uj}$$), BPR minimizes the pairwise logistic loss:

$$
\mathcal{L}_{\text{BPR}} = -\sum_{(u, i, j) \in \mathcal{D}_S} \ln \sigma(\hat{y}_{ui} - \hat{y}_{uj}) + \lambda \Vert \Theta \Vert_2^2,
$$

where $$\sigma(z) = (1 + e^{-z})^{-1}$$. Minimizing $$\mathcal{L}_{\text{BPR}}$$ acts as a smooth surrogate for maximizing per-user **AUC**.

## 4. Matrix Factorization with BPR Loss in PyTorch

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

## References

- Koren, Y., Bell, R., & Volinsky, C. (2009). *Matrix Factorization Techniques for Recommender Systems*. IEEE Computer.
- Sedhain, S. et al. (2015). *AutoRec: Autoencoders Meet Collaborative Filtering*. WWW.
- Rendle, S. et al. (2009). *BPR: Bayesian Personalized Ranking from Implicit Feedback*. UAI.
