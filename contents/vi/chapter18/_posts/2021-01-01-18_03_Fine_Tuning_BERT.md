---
layout: post
title: 18-03 Tiền huấn luyện và Tinh chỉnh BERT cho Các Tác vụ Hạ nguồn
chapter: '18'
order: 4
owner: "Deep Learning Course"
lang: vi
categories:
  - chapter18
---

**BERT** (*Bidirectional Encoder Representations from Transformers*, Devlin và cộng sự, 2019) thống nhất hàng loạt tác vụ NLP dưới một mô hình encoder hai chiều duy nhất: tiền huấn luyện tự giám sát trên kho văn bản lớn, sau đó chỉ cần gắn một tầng đầu ra tuyến tính nhỏ và tinh chỉnh toàn bộ tham số cho từng tác vụ hạ nguồn.

## 1. Biểu diễn Đầu vào và Mục tiêu Tiền huấn luyện

Mỗi đầu vào BERT là một chuỗi đơn hoặc cặp chuỗi được đóng gói bằng token đặc biệt:

$$
\text{[CLS]}\; x_1 \dots x_m\; \text{[SEP]}\; y_1 \dots y_n\; \text{[SEP]}.
$$

Embedding đầu vào tại vị trí $$i$$ là tổng ba thành phần: **token embedding** (subword WordPiece), **segment embedding** (phân biệt đoạn A và đoạn B), và **positional embedding** học được.

Hai mục tiêu tiền huấn luyện đồng thời:

1. **Masked Language Modeling (MLM):** chọn ngẫu nhiên 15% vị trí token (80% thay bằng `[MASK]`, 10% thay bằng token ngẫu nhiên, 10% giữ nguyên) và dự đoán lại token gốc từ ngữ cảnh hai chiều:

$$
\mathcal{L}_{\text{MLM}} = -\sum_{i \in \mathcal{M}} \ln P(w_i \mid \mathbf{w}_{\setminus \mathcal{M}}).
$$

2. **Next Sentence Prediction (NSP):** dùng biểu diễn của `[CLS]` để dự đoán nhị phân liệu đoạn B có thực sự đứng ngay sau đoạn A hay không (các biến thể sau như RoBERTa bỏ NSP vì MLM trên đoạn dài đã đủ).

## 2. Quy chuẩn Tinh chỉnh cho Bốn Nhóm Tác vụ Hạ nguồn

Toàn bộ bộ mã hóa BERT giữ nguyên kiến trúc; chỉ thay đổi định dạng đầu vào và đầu phân loại:

| Nhóm tác vụ | Ví dụ | Định dạng đầu vào | Đầu ra dùng để dự đoán |
| :--- | :--- | :--- | :--- |
| Phân loại văn bản đơn | Phân tích cảm xúc | `[CLS] văn bản [SEP]` | Vector $$\mathbf{h}_{\text{[CLS]}}$$ qua tầng tuyến tính |
| Phân loại cặp văn bản | NLI (SNLI), tương đồng câu | `[CLS] tiền đề [SEP] giả thuyết [SEP]` | Vector $$\mathbf{h}_{\text{[CLS]}}$$ qua tầng tuyến tính |
| Gán nhãn cấp token | NER, gán nhãn từ loại (POS) | `[CLS] w_1 ... w_T [SEP]` | Từng vector $$\mathbf{h}_t$$ qua tầng tuyến tính chung |
| Hỏi–đáp trích xuất | SQuAD | `[CLS] câu hỏi [SEP] đoạn văn [SEP]` | Hai vector trọng số $$\mathbf{w}_s, \mathbf{w}_e$$ chấm điểm vị trí đầu/cuối trên $$\mathbf{h}_t$$ |

## 3. Siêu tham số Tinh chỉnh Tiêu chuẩn

Vì trọng số tiền huấn luyện đã chứa sẵn biểu diễn ngôn ngữ, tinh chỉnh BERT chỉ cần:

- **Tốc độ học nhỏ** ($$2\times 10^{-5}$$ đến $$5\times 10^{-5}$$ với AdamW và warmup tuyến tính 10% số bước).
- **Số epoch ít** (2–4 epoch trên tập dữ liệu cỡ vừa để tránh quên thảm họa *catastrophic forgetting*).
- **Batch size** vừa phải (16 hoặc 32) và cắt chuẩn gradient (*gradient clipping*) ở ngưỡng 1.0.

## 4. Khung Mã Tinh chỉnh BERT cho Phân loại Cặp câu (NLI)

```python
import torch
import torch.nn as nn

class BERTSequenceClassifier(nn.Module):
    """Đầu phân loại tối giản gắn trên một encoder kiểu BERT."""
    def __init__(self, encoder: nn.Module, hidden_size: int = 768, num_classes: int = 3, dropout: float = 0.1):
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, input_ids: torch.Tensor, segment_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        # encoder trả về chuỗi trạng thái ẩn (B, T, H)
        hidden_states = self.encoder(input_ids, segment_ids, attention_mask)
        cls_repr = hidden_states[:, 0, :]  # Trạng thái của token [CLS]
        return self.classifier(self.dropout(cls_repr))
```

## Tài liệu tham khảo

- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL-HLT.
- Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. (2023). *Dive into Deep Learning*, Mục 15.8–15.10 và 16.6–16.7.
