---
layout: post
title: 18-03 Pretraining and Fine-Tuning BERT for Downstream Tasks
chapter: '18'
order: 4
owner: "Deep Learning Course"
lang: en
categories:
  - chapter18
---

**BERT** (*Bidirectional Encoder Representations from Transformers*, Devlin et al., 2019) unified NLP task adaptation under a single bidirectional Transformer encoder: self-supervised pretraining on large unlabeled corpora followed by task-specific fine-tuning with a lightweight output head.

## 1. Input Representation and Pretraining Objectives

BERT formats either a single sequence or a sentence pair using special boundary tokens:

$$
\text{[CLS]}\; x_1 \dots x_m\; \text{[SEP]}\; y_1 \dots y_n\; \text{[SEP]}.
$$

Each position's input representation sums three embeddings: a **WordPiece token embedding**, a **segment embedding** (distinguishing segment A from segment B), and a learned **positional embedding**.

Pretraining optimizes two objectives jointly:

1. **Masked Language Modeling (MLM):** randomly select 15% of token positions (80% replaced with `[MASK]`, 10% with a random token, 10% unchanged) and predict the original tokens from bidirectional context:

$$
\mathcal{L}_{\text{MLM}} = -\sum_{i \in \mathcal{M}} \ln P(w_i \mid \mathbf{w}_{\setminus \mathcal{M}}).
$$

2. **Next Sentence Prediction (NSP):** classify from the `[CLS]` representation whether segment B actually follows segment A (later variants such as RoBERTa drop NSP in favor of longer-context MLM).

## 2. Fine-Tuning Patterns for Downstream Tasks

The encoder architecture stays unchanged; only the input packaging and output head vary:

| Task Family | Examples | Input Format | Prediction Head |
| :--- | :--- | :--- | :--- |
| Single-text classification | Sentiment analysis | `[CLS] text [SEP]` | Linear layer on $$\mathbf{h}_{\text{[CLS]}}$$ |
| Text-pair classification | NLI (SNLI), paraphrase detection | `[CLS] premise [SEP] hypothesis [SEP]` | Linear layer on $$\mathbf{h}_{\text{[CLS]}}$$ |
| Token-level tagging | NER, POS tagging | `[CLS] w_1 ... w_T [SEP]` | Shared linear layer on each $$\mathbf{h}_t$$ |
| Extractive QA | SQuAD | `[CLS] question [SEP] passage [SEP]` | Start/end span scorers $$\mathbf{w}_s^\top \mathbf{h}_t, \mathbf{w}_e^\top \mathbf{h}_t$$ |

## 3. Standard Fine-Tuning Hyperparameters

Because pretrained representations already capture syntax and semantics, fine-tuning uses:

- **Small learning rate:** $$2\times 10^{-5}$$ to $$5\times 10^{-5}$$ with AdamW and linear warmup over the first 10% of steps.
- **Few epochs:** 2–4 epochs on medium-sized datasets to prevent catastrophic forgetting.
- **Moderate batch size:** 16 or 32, with gradient norm clipping at 1.0.

## 4. Minimal PyTorch Wrapper for Sentence-Pair Classification (NLI)

```python
import torch
import torch.nn as nn

class BERTSequenceClassifier(nn.Module):
    """Minimal classification head on top of a BERT-style encoder."""
    def __init__(self, encoder: nn.Module, hidden_size: int = 768, num_classes: int = 3, dropout: float = 0.1):
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, input_ids: torch.Tensor, segment_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden_states = self.encoder(input_ids, segment_ids, attention_mask)  # (B, T, H)
        cls_repr = hidden_states[:, 0, :]  # [CLS] token representation
        return self.classifier(self.dropout(cls_repr))
```

## References

- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL-HLT.
- Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. (2023). *Dive into Deep Learning*, Sections 15.8–15.10 and 16.6–16.7.
