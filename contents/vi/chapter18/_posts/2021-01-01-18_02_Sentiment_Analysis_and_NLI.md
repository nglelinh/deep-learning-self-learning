---
layout: post
title: 18-02 Phân tích Cảm xúc (RNN/TextCNN) và Suy luận Ngôn ngữ Tự nhiên (NLI)
chapter: '18'
order: 3
owner: "Deep Learning Course"
lang: vi
categories:
  - chapter18
---

Hai bài toán ứng dụng kinh điển của Xử lý Ngôn ngữ Tự nhiên (NLP) trước kỷ nguyên LLM là **phân loại văn bản đơn** (như phân tích cảm xúc trên IMDb) và **phân loại cặp câu** (như suy luận ngôn ngữ tự nhiên — NLI trên SNLI). Cách thiết kế kiến trúc cho hai bài toán này minh họa trực tiếp cách dùng BiRNN, TextCNN và cơ chế đối chiếu bằng attention.

## 1. Phân tích Cảm xúc (*Sentiment Analysis*)

Cho chuỗi token $$w_1, \dots, w_T$$ ánh xạ qua tầng nhúng (có thể khởi tạo từ GloVe tiền huấn luyện) thành $$\mathbf{E} \in \mathbb{R}^{T \times d}$$, mục tiêu là phân loại cảm xúc tích cực / tiêu cực.

### 1.1 Dùng RNN Hai chiều (BiLSTM)
Đưa chuỗi nhúng qua BiLSTM nhiều tầng, ghép trạng thái ẩn ở bước đầu và bước cuối $$[\mathbf{h}_1;\, \mathbf{h}_T] \in \mathbb{R}^{4h}$$ (hoặc lấy trung bình toàn chuỗi) rồi đưa qua tầng tuyến tính phân loại. Cách này giữ thứ tự từ và xử lý được phép phủ định tầm xa (*"không hẳn là tệ"*).

### 1.2 Dùng Mạng Tích chập 1D (TextCNN)
**TextCNN** (Kim, 2014) áp dụng song song nhiều bộ lọc tích chập 1D theo chiều thời gian với độ rộng khác nhau $$k \in \{3, 4, 5\}$$ (hoạt động như bộ phát hiện $$n$$-gram mềm), theo sau bởi **Max-Over-Time Pooling** lấy giá trị cực đại trên toàn chuỗi cho mỗi kênh lọc rồi ghép các vector kết quả lại trước tầng tuyến tính. TextCNN song song hóa hoàn toàn theo độ dài chuỗi nên huấn luyện nhanh hơn BiLSTM đáng kể.

## 2. Suy luận Ngôn ngữ Tự nhiên (*Natural Language Inference — NLI*)

Cho cặp câu gồm **tiền đề (*premise*)** $$\mathbf{A} = (\mathbf{a}_1, \dots, \mathbf{a}_m)$$ và **giả thuyết (*hypothesis*)** $$\mathbf{B} = (\mathbf{b}_1, \dots, \mathbf{b}_n)$$, mô hình phân loại mối quan hệ vào ba lớp: **kéo theo (*entailment*)**, **mâu thuẫn (*contradiction*)** hoặc **trung lập (*neutral*)**.

### Mô hình Decomposable Attention (Parikh và cộng sự, 2016)
Thay vì mã hóa độc lập hai câu rồi mới so sánh, kiến trúc phân rã bài toán thành ba bước dùng attention mềm:

1. **Đối chiếu (*Attend*):** tính ma trận tương đồng $$e_{ij} = F(\mathbf{a}_i)^\top F(\mathbf{b}_j)$$ (với $$F$$ là MLP), rồi tạo biểu diễn căn chỉnh chéo:

$$
\boldsymbol{\beta}_i = \sum_{j=1}^n \frac{\exp(e_{ij})}{\sum_{k=1}^n \exp(e_{ik})}\,\mathbf{b}_j, \qquad \boldsymbol{\alpha}_j = \sum_{i=1}^m \frac{\exp(e_{ij})}{\sum_{k=1}^m \exp(e_{kj})}\,\mathbf{a}_i.
$$

2. **So sánh (*Compare*):** so sánh từng từ với phần tương ứng ở câu kia qua MLP $$G$$:

$$
\mathbf{v}_{A,i} = G([\mathbf{a}_i;\, \boldsymbol{\beta}_i]), \qquad \mathbf{v}_{B,j} = G([\mathbf{b}_j;\, \boldsymbol{\alpha}_j]).
$$

3. **Tổng hợp (*Aggregate*):** cộng dồn theo chiều dài câu $$\mathbf{v}_A = \sum_i \mathbf{v}_{A,i}$$, $$\mathbf{v}_B = \sum_j \mathbf{v}_{B,j}$$ rồi phân loại ba lớp qua $$\hat{\mathbf{y}} = H([\mathbf{v}_A;\, \mathbf{v}_B])$$.

## 3. Mã Minh họa TextCNN và Decomposable Attention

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
        A, B = self.emb(premise), self.emb(hypothesis)        # (B, m, D), (B, n, D)
        E = torch.bmm(self.F(A), self.F(B).transpose(1, 2))   # (B, m, n)
        beta = torch.bmm(F.softmax(E, dim=-1), B)             # (B, m, D)
        alpha = torch.bmm(F.softmax(E.transpose(1, 2), dim=-1), A)
        v_A = self.G(torch.cat([A, beta], dim=-1)).sum(dim=1)
        v_B = self.G(torch.cat([B, alpha], dim=-1)).sum(dim=1)
        return self.H(torch.cat([v_A, v_B], dim=-1))
```

## Tài liệu tham khảo

- Kim, Y. (2014). *Convolutional Neural Networks for Sentence Classification*. EMNLP.
- Parikh, A. P. et al. (2016). *A Decomposable Attention Model for Natural Language Inference*. EMNLP.
- Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. (2023). *Dive into Deep Learning*, Mục 16.1–16.5.
