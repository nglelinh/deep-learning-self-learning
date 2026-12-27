---
layout: post
title: 06-02 Deep RNNs, Bidirectional RNNs, Seq2Seq, and Beam Search
chapter: '06'
order: 7
owner: "Deep Learning Course"
lang: en
categories:
  - chapter06
---

Beyond gated cells (LSTM and GRU), modern recurrent architectures extend sequence modeling in three directions: stacking recurrent layers in depth, encoding context bidirectionally, and coupling an Encoder–Decoder (Seq2Seq) with Beam Search decoding.

## 1. Deep Recurrent Neural Networks

An $$L$$-layer deep RNN stacks hidden states vertically: at step $$t$$, layer $$\ell \in \{1, \dots, L\}$$ takes both the hidden state from the layer below $$\mathbf{H}_t^{(\ell-1)}$$ (with $$\mathbf{H}_t^{(0)} = \mathbf{X}_t$$) and its own previous hidden state $$\mathbf{H}_{t-1}^{(\ell)}$$:

$$
\mathbf{H}_t^{(\ell)} = \phi_\ell\!\left(\mathbf{H}_t^{(\ell-1)} \mathbf{W}_{xh}^{(\ell)} + \mathbf{H}_{t-1}^{(\ell)} \mathbf{W}_{hh}^{(\ell)} + \mathbf{b}_h^{(\ell)}\right), \qquad \mathbf{O}_t = \mathbf{H}_t^{(L)} \mathbf{W}_{hq} + \mathbf{b}_q.
$$

Lower layers capture local sequence patterns while deeper layers represent higher-level structure. For $$L \ge 2$$, dropout is applied between layers (rather than along the recurrent time connections), often paired with residual skips across layers.

## 2. Bidirectional RNNs

When the full input sequence is available in advance (e.g., POS tagging, named-entity recognition, or machine translation encoding), predicting at step $$t$$ benefits from both past and future context. A bidirectional RNN runs two independent hidden recurrences in opposite directions:

$$
\overrightarrow{\mathbf{H}}_t = \phi\!\left(\mathbf{X}_t \mathbf{W}_{xh}^{(f)} + \overrightarrow{\mathbf{H}}_{t-1} \mathbf{W}_{hh}^{(f)} + \mathbf{b}_h^{(f)}\right), \qquad \overleftarrow{\mathbf{H}}_t = \phi\!\left(\mathbf{X}_t \mathbf{W}_{xh}^{(b)} + \overleftarrow{\mathbf{H}}_{t+1} \mathbf{W}_{hh}^{(b)} + \mathbf{b}_h^{(b)}\right),
$$

and concatenates them as $$\mathbf{H}_t = [\overrightarrow{\mathbf{H}}_t;\, \overleftarrow{\mathbf{H}}_t] \in \mathbb{R}^{n \times 2h}$$.

**Scope restriction:** Bidirectional RNNs cannot be used for causal autoregressive language modeling or online forecasting because future inputs $$t+1, \dots, T$$ are unavailable at inference time.

## 3. Encoder–Decoder Architecture and Seq2Seq for Machine Translation

In machine translation, the source sequence $$\mathbf{x}_{1:T}$$ and target sequence $$\mathbf{y}_{1:T'}$$ differ in length and alignment. **Sequence-to-Sequence (Seq2Seq)** separates the problem into two stages:

1. **Encoder:** processes $$x_1, \dots, x_T$$ with a multi-layer RNN/LSTM/GRU and summarizes it into a context vector $$\mathbf{c} = q(\mathbf{h}_1, \dots, \mathbf{h}_T)$$ (most simply $$\mathbf{c} = \mathbf{h}_T$$).
2. **Decoder:** generates target tokens autoregressively conditioned on $$\mathbf{c}$$ and previously emitted tokens:

$$
P(y_1, \dots, y_{T'} \mid x_1, \dots, x_T) = \prod_{t'=1}^{T'} P(y_{t'} \mid y_1, \dots, y_{t'-1}, \mathbf{c}).
$$

During training, **teacher forcing** feeds the ground-truth token $$y_{t'-1}$$ into decoder step $$t'$$ instead of the predicted token $$\hat{y}_{t'-1}$$, while masking out `<pad>` positions in the cross-entropy loss. Translation quality is commonly measured with **BLEU** (n-gram precision with a brevity penalty).

## 4. Beam Search

Exhaustive search over all sequences of length $$T'$$ requires evaluating $$\vert\mathcal{Y}\vert^{T'}$$ candidates. **Greedy search** selects $$\arg\max P(y_{t'} \mid y_{<t'}, \mathbf{c})$$ at each step, which can miss higher-probability full sequences.

**Beam search** with beam width $$k$$ retains the top $$k$$ partial hypotheses at every step:

1. At $$t' = 1$$, keep the $$k$$ highest-probability initial tokens.
2. At $$t' > 1$$, expand each of the $$k$$ prefixes across all $$\vert\mathcal{Y}\vert$$ vocabulary tokens (yielding $$k\vert\mathcal{Y}\vert$$ candidates) and retain the $$k$$ sequences with the highest cumulative log-probability.
3. Score completed hypotheses of differing lengths $$L$$ with length normalization to prevent bias toward short outputs:

$$
\text{score}(y_1, \dots, y_L) = \frac{1}{L^\alpha}\sum_{t'=1}^L \ln P(y_{t'} \mid y_1, \dots, y_{t'-1}, \mathbf{c}), \qquad \alpha \in [0.6, 1.0].
$$

Setting $$k = 1$$ recovers greedy decoding; letting $$k \to \infty$$ approaches exact search.

## 5. Concise Implementation (BiGRU Seq2Seq and Beam Search)

```python
import torch
import torch.nn as nn

class Seq2SeqGRU(nn.Module):
    def __init__(self, src_vocab: int, tgt_vocab: int, emb_dim: int = 64, hid_dim: int = 128, num_layers: int = 2):
        super().__init__()
        self.src_emb = nn.Embedding(src_vocab, emb_dim)
        self.tgt_emb = nn.Embedding(tgt_vocab, emb_dim)
        self.encoder = nn.GRU(emb_dim, hid_dim, num_layers=num_layers, batch_first=True, bidirectional=True)
        self.bridge = nn.Linear(2 * hid_dim, hid_dim)
        self.decoder = nn.GRU(emb_dim, hid_dim, num_layers=num_layers, batch_first=True)
        self.head = nn.Linear(hid_dim, tgt_vocab)

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        _, h_enc = self.encoder(self.src_emb(src))  # (2*L, B, H)
        L = self.encoder.num_layers
        h_cat = torch.cat([h_enc[0:2*L:2], h_enc[1:2*L:2]], dim=-1)  # (L, B, 2H)
        h_dec0 = torch.tanh(self.bridge(h_cat))                      # (L, B, H)
        dec_out, _ = self.decoder(self.tgt_emb(tgt_in), h_dec0)
        return self.head(dec_out)

def beam_search_step(beams, next_log_probs_fn, beam_size: int, eos_id: int, max_len: int = 20, alpha: float = 0.75):
    """beams: list of (token_sequence, cumulative_log_prob)."""
    completed = []
    for _ in range(max_len):
        candidates = []
        for seq, score in beams:
            if seq[-1] == eos_id:
                completed.append((seq, score))
                continue
            log_probs = next_log_probs_fn(seq)
            topk_vals, topk_ids = torch.topk(log_probs, beam_size)
            for v, idx in zip(topk_vals.tolist(), topk_ids.tolist()):
                candidates.append((seq + [idx], score + v))
        if not candidates:
            break
        candidates.sort(key=lambda item: item[1], reverse=True)
        beams = candidates[:beam_size]
    all_hyps = completed + beams
    return max(all_hyps, key=lambda item: item[1] / (len(item[0]) ** alpha))
```

## References

- Sutskever, I., Vinyals, O., & Le, Q. V. (2014). *Sequence to Sequence Learning with Neural Networks*. NeurIPS.
- Cho, K. et al. (2014). *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation*. EMNLP.
- Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. (2023). *Dive into Deep Learning*, Chapter 10.
