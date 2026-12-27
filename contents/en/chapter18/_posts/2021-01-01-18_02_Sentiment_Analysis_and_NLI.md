---
layout: post
title: 18-02 Sentiment Analysis (RNN/TextCNN) and Natural Language Inference (NLI)
chapter: '18'
order: 3
owner: "Deep Learning Course"
lang: en
categories:
  - chapter18
---

Two foundational NLP application benchmarks are **single-text classification** (sentiment analysis on IMDb) and **text-pair classification** (Natural Language Inference on SNLI). They illustrate BiRNNs, TextCNN, and cross-sequence attention alignment.

## 1. Sentiment Analysis

Given a token sequence $$w_1, \dots, w_T$$ mapped via an embedding layer (optionally initialized with pretrained GloVe vectors) to $$\mathbf{E} \in \mathbb{R}^{T \times d}$$, the model predicts positive vs. negative polarity.

### 1.1 Bidirectional RNN (BiLSTM)
A multi-layer BiLSTM encodes the sequence in both directions; concatenating the first and last hidden states $$[\mathbf{h}_1;\, \mathbf{h}_T] \in \mathbb{R}^{4h}$$ (or mean-pooling across time) feeds a linear classifier. This captures word order and long-range negation.

### 1.2 1D Convolutional Network (TextCNN)
**TextCNN** (Kim, 2014) runs parallel 1D convolutional kernels of widths $$k \in \{3, 4, 5\}$$ along the sequence axis (acting as learned $$n$$-gram detectors), applies **max-over-time pooling** per filter channel, and concatenates the pooled activations into a linear classification head. Full parallelism over sequence length makes TextCNN substantially faster to train than BiLSTM.

## 2. Natural Language Inference (NLI)

Given a **premise** $$\mathbf{A} = (\mathbf{a}_1, \dots, \mathbf{a}_m)$$ and a **hypothesis** $$\mathbf{B} = (\mathbf{b}_1, \dots, \mathbf{b}_n)$$, NLI classifies their logical relationship into **entailment**, **contradiction**, or **neutral**.

### Decomposable Attention (Parikh et al., 2016)
Rather than encoding each sentence independently, the model decomposes comparison into three steps:

1. **Attend:** compute soft alignment scores $$e_{ij} = F(\mathbf{a}_i)^\top F(\mathbf{b}_j)$$ (with MLP $$F$$) and form cross-aligned representations:

$$
\boldsymbol{\beta}_i = \sum_{j=1}^n \frac{\exp(e_{ij})}{\sum_{k=1}^n \exp(e_{ik})}\,\mathbf{b}_j, \qquad \boldsymbol{\alpha}_j = \sum_{i=1}^m \frac{\exp(e_{ij})}{\sum_{k=1}^m \exp(e_{kj})}\,\mathbf{a}_i.
$$

2. **Compare:** compare each token with its aligned counterpart via MLP $$G$$:

$$
\mathbf{v}_{A,i} = G([\mathbf{a}_i;\, \boldsymbol{\beta}_i]), \qquad \mathbf{v}_{B,j} = G([\mathbf{b}_j;\, \boldsymbol{\alpha}_j]).
$$

3. **Aggregate:** sum over sequence positions $$\mathbf{v}_A = \sum_i \mathbf{v}_{A,i}$$, $$\mathbf{v}_B = \sum_j \mathbf{v}_{B,j}$$, and classify via $$\hat{\mathbf{y}} = H([\mathbf{v}_A;\, \mathbf{v}_B])$$.

## 3. PyTorch Implementation (TextCNN and Decomposable Attention)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class TextCNN(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 100, kernel_sizes=(3, 4, 5), num_channels=(100, 100, 100), num_classes: int = 2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.convs = nn.ModuleList([nn.Conv1d(emb_dim, c, k) for c, k in zip(num_channels, kernel_sizes)])
        self.dropout = nn.Dropout(0.5)
        self.head = nn.Linear(sum(num_channels), num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.emb(x).transpose(1, 2)  # (B, D, T)
        pooled = [F.relu(conv(e)).max(dim=-1).values for conv in self.convs]
        return self.head(self.dropout(torch.cat(pooled, dim=-1)))

class DecomposableAttentionNLI(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 100, hid_dim: int = 128, num_classes: int = 3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.F = nn.Sequential(nn.Linear(emb_dim, hid_dim), nn.ReLU(), nn.Linear(hid_dim, hid_dim), nn.ReLU())
        self.G = nn.Sequential(nn.Linear(2 * emb_dim, hid_dim), nn.ReLU(), nn.Linear(hid_dim, hid_dim), nn.ReLU())
        self.H = nn.Sequential(nn.Linear(2 * hid_dim, hid_dim), nn.ReLU(), nn.Linear(hid_dim, num_classes))

    def forward(self, premise: torch.Tensor, hypothesis: torch.Tensor) -> torch.Tensor:
        A, B = self.emb(premise), self.emb(hypothesis)
        E = torch.bmm(self.F(A), self.F(B).transpose(1, 2))
        beta = torch.bmm(F.softmax(E, dim=-1), B)
        alpha = torch.bmm(F.softmax(E.transpose(1, 2), dim=-1), A)
        v_A = self.G(torch.cat([A, beta], dim=-1)).sum(dim=1)
        v_B = self.G(torch.cat([B, alpha], dim=-1)).sum(dim=1)
        return self.H(torch.cat([v_A, v_B], dim=-1))
```

## References

- Kim, Y. (2014). *Convolutional Neural Networks for Sentence Classification*. EMNLP.
- Parikh, A. P. et al. (2016). *A Decomposable Attention Model for Natural Language Inference*. EMNLP.
- Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. (2023). *Dive into Deep Learning*, Sections 16.1–16.5.
