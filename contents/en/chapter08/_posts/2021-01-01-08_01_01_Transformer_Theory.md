---
layout: post
title: 08-01-01 Transformer Theory
chapter: '08'
order: 3
owner: Deep Learning Course
lang: en
categories:
- chapter08
---

Every sub-component inside a Transformer block was forged to solve a specific mathematical instability. Remove LayerNorm or place it poorly at high learning rates, and deep Transformers diverge; remove the $$4\times$$ expansion inside the position-wise FFN, and the model loses its nonlinear representational capacity; remove sinusoidal/relative phase shifts, and attention cannot distinguish word order. Reading the Transformer block as a unified dynamical system—residual stream, normalization, attention mixing, and FFN expansion—makes every hyperparameter choice transparent.

## Key ideas: Mathematical Theory of the Transformer Block

- **Sinusoidal Positional Encodings & Linear Shift Property**: Encoding position $$p$$ with $$\sin(p / 10000^{2i/d})$$ and $$\cos(p / 10000^{2i/d})$$ ensures that any fixed offset $$\Delta$$ corresponds to an exact $$2 \times 2$$ orthogonal rotation matrix independent of $$p$$, letting attention compute relative distances via linear projections.
- **Pre-LN vs. Post-LN Residual Dynamics**: The original 2017 paper used Post-LN ($$\text{LN}(x + F(x))$$), which required delicate learning-rate warmup to prevent early gradient explosion. Modern LLMs use Pre-LN ($$x + F(\text{LN}(x))$$), keeping a completely clean, unnormalized identity residual highway from input to output.
- **Position-Wise Feed-Forward Network (FFN)**: Applied identically to each token position, $$\text{FFN}(x) = W_2 \sigma(W_1 x + b_1) + b_2$$ expands dimension $$d_{\text{model}} \to 4 d_{\text{model}} \to d_{\text{model}}$$ and actually holds **two-thirds** of a standard Transformer block's parameters!
- **Cross-Entropy Label Smoothing & Weight Tying**: Sharing the input token embedding matrix with the final output unembedding projection ($$W_{\text{out}} = W_{\text{emb}}^\top$$) saves tens of millions of parameters while regularizing the logit space.

### Worked example: Exact Parameter Audit of One Transformer Block

Consider a canonical Transformer encoder/decoder block with $$d_{\text{model}} = 512$$, $$h = 8$$ heads, and $$d_{\text{ff}} = 4 d_{\text{model}} = 2{,}048$$ (including biases):

1. **Multi-Head Self-Attention (`W_Q, W_K, W_V, W_O`)**:
   $$4 \times (512 \times 512 + 512) = 4 \times 262{,}656 = 1{,}050{,}624.$$
2. **Position-wise FFN (`512 -> 2048 -> 512`)**:
   - First linear: $$512 \times 2{,}048 + 2{,}048 = 1{,}050{,}624$$.
   - Second linear: $$2{,}048 \times 512 + 512 = 1{,}049{,}088$$.
   - FFN subtotal: $$2{,}099{,}712$$.
3. **Two LayerNorm layers** ($$\gamma, \beta \in \mathbb{R}^{512}$$ each):
   $$2 \times (2 \times 512) = 2{,}048.$$
4. **Grand total per block**:
   $$1{,}050{,}624 + 2{,}099{,}712 + 2{,}048 = 3{,}152{,}384 \approx 12 d_{\text{model}}^2.$$
   Notice the iconic rule of thumb: **$$12 d_{\text{model}}^2$$** parameters per Transformer block—with **$$66.6\%$$** inside the FFN and **$$33.3\%$$** inside self-attention!

# Transformer Theory

![Transformer Architecture]({{ site.baseurl }}/img/chapter_img/chapter08/transformer_architecture.png)
*Encoder–decoder Transformer (Vaswani et al., 2017)*

## 1. Concept Overview

The Transformer is an architecture for sequence (and “sequence-like”) data built primarily from **multi-head attention** and **position-wise feed-forward networks**, wrapped in residual connections and layer normalization. Introduced by Vaswani et al. (2017) for machine translation, it discarded recurrence and convolution as the main sequence operators.

### What was wrong with “just use a better RNN”?

Even excellent RNNs (LSTM/GRU) have structural constraints:

| Constraint | Effect |
|------------|--------|
| Left-to-right state updates | Hard to parallelize over length during training |
| Long dependency path | Early tokens must survive many steps to affect late predictions |
| Fixed-size hidden state | Soft bottleneck for very rich context |

Attention already showed that models can *look up* relevant states. The Transformer’s claim was sharper: **you do not need recurrence at all** if every layer lets every position attend to every other position (with masks when needed) and then applies a strong local MLP.

### Three product families from one architecture

| Family | Structure | Examples |
|--------|-----------|----------|
| Encoder-only | Bidirectional self-attention | BERT, RoBERTa |
| Decoder-only | Causal self-attention | GPT-2/3/4, LLaMA |
| Encoder–decoder | Encoder + cross-attn decoder | Original Transformer, T5, BART |

Same layer primitives; different attention patterns and training objectives.

### Building blocks (preview)

1. Token + positional embeddings  
2. Stacked encoder layers: self-attn → FFN (each with residual + norm)  
3. Stacked decoder layers: *masked* self-attn → cross-attn → FFN  
4. Output projection to vocabulary (generation) or task heads (classification)

![Full architecture + Multi-Head / Scaled Dot-Product zoom]({{ site.baseurl }}/img/chapter_img/chapter08/tf_full_arch_multihead_zoom.jpg)
*Figure: Encoder–decoder with multi-head and scaled dot-product attention zoomed in. (Illustration from a Transformer Attention video)*

Chapter 07 already covered attention math. This lesson places that math inside the **full system**, with special focus on **order** (positional encoding) and **layer composition**.

---

## 2. Mathematical Foundation

### Short Video: Positional Encoding — Multi-Frequency Sinusoids & 2D Position Rotations

<div class="reel-video" style="text-align:center;margin:1.5rem 0;">
<video controls playsinline preload="metadata" style="width:100%;max-width:360px;height:auto;aspect-ratio:9/16;border-radius:8px;background:#060b18;" src="{{ site.baseurl }}/public/videos/reels/posenc-isometric-sinusoid.mp4"></video>
</div>

58-second narrated visual walkthrough (Vietnamese voiceover): illustrating permutation invariance in Self-Attention, multi-frequency sine and cosine waves forming a unique 3D isometric positional fingerprint matrix, and the 2D rotation property $$\text{PE}(pos + k) = R(\omega k)\,\text{PE}(pos)$$ that underpins relative distance awareness and modern RoPE.

### 2.1 Input representation

Let tokens be indices $$t_1,\ldots,t_L$$. An embedding matrix $$E$$ maps them to vectors:

$$\mathbf{x}_i^{(0)} = E_{t_i} + \mathbf{p}_i \in \mathbb{R}^{d_{\mathrm{model}}}$$

where $$\mathbf{p}_i$$ is a **positional encoding** (fixed or learned). Stack rows:

$$\mathbf{X}^{(0)} \in \mathbb{R}^{L \times d_{\mathrm{model}}}.$$

(Batch dimension $$B$$ is always present in code: $$(B,L,d)$$.)

### 2.2 Scaled multi-head self-attention (model interface)

With learned projections (see Chapter 07 for details):

$$
\mathrm{MultiHead}(\mathbf{X})
= \mathrm{Concat}_h\!\left(
  \mathrm{Attention}(\mathbf{X}W_h^Q,\mathbf{X}W_h^K,\mathbf{X}W_h^V)
\right) W^O
$$

$$
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V
$$

where $$M$$ is an optional additive mask (padding and/or causal).

**Role in the Transformer:** this is the *communication* step—positions exchange information.

### 2.3 Position-wise feed-forward network (FFN)

Applied **independently** to each position (same weights for all positions):

$$
\mathrm{FFN}(\mathbf{z}) = W_2\,\sigma(W_1\mathbf{z}+\mathbf{b}_1)+\mathbf{b}_2
$$

with typical widths $$d_{\mathrm{model}} \to d_{\mathrm{ff}} \to d_{\mathrm{model}}$$ and $$d_{\mathrm{ff}} \approx 4\,d_{\mathrm{model}}$$. Activation $$\sigma$$ was ReLU in the original paper; modern models often use GELU or SwiGLU variants.

**Why FFN exists:** multi-head attention is essentially a *data-dependent linear mixture* of values (plus projections). Without a nonlinear MLP per position, stacking attention layers has limited per-token computational power. Attention mixes; FFN *computes*.

### 2.4 Residual connections and LayerNorm

Original (“Post-LN”) encoder sublayer:

$$
\mathbf{Y} = \mathrm{LayerNorm}\big(\mathbf{X} + \mathrm{Sublayer}(\mathbf{X})\big)
$$

where Sublayer is MultiHead or FFN. Many modern models use **Pre-LN**:

$$
\mathbf{Y} = \mathbf{X} + \mathrm{Sublayer}\big(\mathrm{LayerNorm}(\mathbf{X})\big)
$$

which often trains more stably at depth.

**Residuals** keep gradient highways; **LayerNorm** stabilizes activation scales across tokens and layers.

### 2.5 Full encoder layer

Post-LN form (as in the original paper):

$$
\begin{aligned}
\mathbf{U} &= \mathrm{LayerNorm}\big(\mathbf{X} + \mathrm{MultiHeadSelfAttn}(\mathbf{X})\big) \\
\mathbf{Z} &= \mathrm{LayerNorm}\big(\mathbf{U} + \mathrm{FFN}(\mathbf{U})\big)
\end{aligned}
$$

Stack $$N$$ such layers (often $$N=6$$ in the base model, far more in LLMs).

### 2.6 Full decoder layer

Three sublayers:

1. **Masked self-attention** over previously generated tokens (causal mask).  
2. **Cross-attention** where queries come from the decoder stream and keys/values come from encoder outputs.  
3. **FFN** as above.

$$
\begin{aligned}
\mathbf{U} &= \mathrm{LN}\big(\mathbf{Y} + \mathrm{MaskedSelfAttn}(\mathbf{Y})\big) \\
\mathbf{V} &= \mathrm{LN}\big(\mathbf{U} + \mathrm{CrossAttn}(\mathbf{U}, \mathbf{H}_{\mathrm{enc}}, \mathbf{H}_{\mathrm{enc}})\big) \\
\mathbf{Z} &= \mathrm{LN}\big(\mathbf{V} + \mathrm{FFN}(\mathbf{V})\big)
\end{aligned}
$$

**Causal mask:** for query position $$i$$, forbid keys $$j > i$$ so the model cannot “see the future” when trained with teacher forcing.

### 2.7 Positional encoding (sinusoidal)

Attention alone is **permutation-equivariant** in content: without position signals, order is invisible. The original PE:

$$
\begin{aligned}
PE_{(pos,2i)} &= \sin\!\big(pos / 10000^{2i/d_{\mathrm{model}}}\big) \\
PE_{(pos,2i+1)} &= \cos\!\big(pos / 10000^{2i/d_{\mathrm{model}}}\big)
\end{aligned}
$$

![PE formulas + token matrix]({{ site.baseurl }}/img/chapter_img/chapter08/pe_formula_and_token_matrix.jpg)
*Figure: Each token has a $$d_{\mathrm{model}}$$ vector; PE uses sin/cos of $$pos$$ and frequency index $$i$$. (Illustration from a Position Encoding video)*

![pos = token index in the sentence]({{ site.baseurl }}/img/chapter_img/chapter08/pe_pos_index_sentence.jpg)
*Figure: $$pos = 0,1,2,\ldots$$ in token order. (Illustration from a Position Encoding video)*

**Reading dimension indices.** For $$d_{\mathrm{model}}=512$$, frequency index $$i$$ runs $$0\ldots 255$$: each $$i$$ produces **two** dimensions — even $$2i$$ uses **sin**, odd $$2i+1$$ uses **cos**.

![Table i → sin/cos dimensions]({{ site.baseurl }}/img/chapter_img/chapter08/pe_i_range_sin_cos_dims.jpg)
*Figure: $$i=0\to$$ dims 0 (sin), 1 (cos); …; $$i=255\to$$ dims 510, 511. (Illustration from a Position Encoding video)*

![Even dims sin / odd dims cos]({{ site.baseurl }}/img/chapter_img/chapter08/pe_even_odd_dims.jpg)
*Figure: Sin fills even slots, cos fills odd slots of the PE vector. (Illustration from a Position Encoding video)*

![Sin and cos]({{ site.baseurl }}/img/chapter_img/chapter08/pe_sin_cos_formula_plot.jpg)
*Figure: Sin/cos pair at the same frequency — the wave basis for PE. (Illustration from a Position Encoding video)*

![Multiple frequencies by i]({{ site.baseurl }}/img/chapter_img/chapter08/pe_multiple_frequencies_i.jpg)
*Figure: Each $$i$$ has a different frequency; small $$i$$ = slow waves, large $$i$$ = fast waves. (Illustration from a Position Encoding video)*

**Sampling a PE vector at one position.** Fix $$pos$$; for each $$i$$ read one point on sin and one on cos → stack into a length-$$d_{\mathrm{model}}$$ vector.

![Sample PE at pos=0]({{ site.baseurl }}/img/chapter_img/chapter08/pe_sample_values_pos0.jpg)
*Figure: Column at $$pos=0$$ — PE components for the first token. (Illustration from a Position Encoding video)*

![Sample PE at pos=3]({{ site.baseurl }}/img/chapter_img/chapter08/pe_sample_values_pos3.jpg)
*Figure: Same procedure at $$pos=3$$ — a different vector because the waves have phase-shifted. (Illustration from a Position Encoding video)*

**Add to the embedding.** Token embedding and PE share the same width; the actual input is usually:

$$
\mathbf{x}_{pos} = \mathrm{TokenEmb}(w_{pos}) + \mathrm{PE}_{pos}
$$

![Token emb vs PE (same 512-d)]({{ site.baseurl }}/img/chapter_img/chapter08/pe_input_emb_vs_positional.jpg)
*Figure: Two same-$$d_{\mathrm{model}}$$ vectors — elementwise sum “glues” order onto content. (Illustration from a Position Encoding video)*

![Token emb columns (purple) + PE columns (green)]({{ site.baseurl }}/img/chapter_img/chapter08/pe_token_emb_plus_pe_columns.jpg)
*Figure: Each position has a token-embedding column and a matching PE column. (Illustration from a Position Encoding video)*

Properties:

- Deterministic; no learned parameters.  
- Unique “fingerprint” per position via multi-frequency sinusoids.  
- Relative offsets are linear transforms of PE vectors, which helps learning relative-distance patterns.  
- Can, in principle, extrapolate beyond training lengths better than naive learned absolute embeddings (though real extrapolation still needs care).

**Alternatives:** learned absolute embeddings (BERT/GPT), relative bias (T5, Shaw), RoPE (modern LLMs). The *problem* is always the same: inject order into a content-based mixer.

### 2.8 Complexity

Dense self-attention costs $$O(L^2 d)$$ time and $$O(L^2)$$ memory for scores. That is the tax paid for global communication. For long documents, sparse/linear attention variants become necessary; for typical sentence/paragraph lengths, dense attention is the default.

### 2.9 Training objective sketch (original MT model)

Encoder reads source tokens; decoder predicts next target token with cross-entropy under teacher forcing. Modern encoder-only models use masked LM; decoder-only models use next-token LM. Architecture stays related; **objective + mask pattern** change the product behavior.

---

## 3. Example / Intuition

### 3.1 One encoder token’s journey

Sentence: `I love deep learning`. Focus on position **learning**.

In layer 1 self-attention, its query may put large weight on `deep` and itself, producing a mixture that already means “deep learning” rather than bare “learning.” The FFN then nonlinearly reshapes that mixture. Deeper layers further refine roles (syntax, semantics) as attention patterns become more abstract.

All four positions do this **in parallel** via matrix multiplies—unlike an RNN that would need four sequential steps.

### 3.2 One decoder step

Generating French `profond` after `J' aime l'apprentissage`:

1. **Masked self-attn** attends only to earlier French tokens (coherence of the hypothesis so far).  
2. **Cross-attn** looks at English encoder states; mass should concentrate on `deep`.  
3. **FFN + softmax over vocab** proposes `profond`.

If the causal mask is wrong, the model cheats during training and collapses at true autoregressive inference.

### 3.3 Encoder-only vs decoder-only

- **BERT (encoder-only):** bidirectional self-attn + masked LM → strong *understanding* representations.  
- **GPT (decoder-only):** causal self-attn + next-token LM → strong *generation*.  

Same MultiHead/FFN blocks; different masks and data flow.

### 3.4 Example: IMDb sentiment classification with an encoder-only Transformer

The video [Transformer và Self-Attention hoạt động như thế nào? Giải thích AI phía sau ChatGPT cực dễ hiểu](https://www.facebook.com/share/v/1CxzUzkYuP/?mibextid=wwXIfr) ("How do Transformers and self-attention work?") by Machine Learning Thực Chiến traces tokenization, embeddings, positional encoding, Q/K/V self-attention and multi-head attention, and then trains a Transformer on the [IMDb](https://ai.stanford.edu/~amaas/data/sentiment/) movie-review dataset (Maas et al., 2011) for sentiment classification. This section follows that pipeline for one review sentence.

Consider the sentence `The movie is not good.` with the label **negative**. The model is a BERT-style encoder-only Transformer with bidirectional self-attention and a `[CLS]` token at the start of the sequence.

1. **Tokenization.** The sentence is split into tokens, and two special tokens are added: `[CLS]` at the start and `[SEP]` at the end. With word-level splitting, the input is `[CLS] The movie is not good . [SEP]` (8 tokens).
2. **Token and positional embeddings.** Each token is looked up as a $$d$$-dimensional vector and added to the positional embedding of its position. The result is a matrix $$X^{(0)} \in \mathbb{R}^{8 \times d}$$. At this stage, the vector of `good` does not depend on the preceding `not`.
3. **Encoder blocks.** Each block consists of bidirectional multi-head self-attention and an FFN, with residual connections and LayerNorm. Without a causal mask, every token can attend to every other token, including later ones. The token `good` therefore receives information from `not`, and its representation after the blocks carries the negated meaning. Likewise, `not` receives information from `good`, the word it negates. Different heads can focus on different relations, such as the link between a negation and an adjective, or between a subject and a predicate.
4. **Pooling.** The output vector at the `[CLS]` position, written $$h_{\text{[CLS]}}$$, serves as the representation of the whole sentence. An alternative is to average the output vectors of all tokens (mean pooling), excluding padding positions.
5. **Classification head.** A linear layer maps $$h_{\text{[CLS]}}$$ to a single logit $$z = w^{\top} h_{\text{[CLS]}} + b$$, and the sigmoid function gives the probability that the sentence is positive:

$$
P(\text{positive} \mid \text{sentence}) = \sigma(z) = \frac{1}{1 + e^{-z}}.
$$

The model is trained with the binary cross-entropy loss on (review, label) pairs from IMDb. The whole sentence is processed in one forward pass and yields one label.

<div class="textbook-theorem" markdown="1">
**Classification and generation on the same block.** An encoder-only Transformer uses bidirectional self-attention and pools the whole sequence into one representation to predict a single label. A decoder-only Transformer uses causal self-attention and predicts the next token from the hidden state at the last position, then repeats this step to generate a sequence.
</div>

<img src="{{ site.baseurl }}/img/chapter_img/chapter08/encoder_vs_decoder_flow_en.svg" alt="Data flow of an encoder-only Transformer for IMDb sentiment classification and of decoder-only GPT-2 in Transformer Explainer" style="max-width: 100%; height: auto;" />

*Figure: Data flow of an encoder-only Transformer for IMDb sentiment classification (left) and of decoder-only GPT-2 in Transformer Explainer (right).*

| Aspect | Encoder-only (IMDb classification) | Decoder-only (GPT-2 in [Transformer Explainer](https://poloclub.github.io/transformer-explainer/)) |
|---|---|---|
| Attention mask | Bidirectional; every token sees the whole sentence | Causal; every token sees only itself and earlier tokens |
| Output used for prediction | Vector at `[CLS]`, or the mean over tokens | Hidden state at the last position |
| Final output | Linear layer and sigmoid (or two-class softmax) for the sentiment label | Linear layer and softmax over 50,257 vocabulary tokens, adjusted by temperature, top-k and top-p |
| Result | One label for the whole sentence | One next token, appended to the sequence and repeated |
| Training objective | Supervised classification (cross-entropy) | Next-token language modeling |

The steps in the right column can be observed directly on GPT-2 small in [08-02 Transformer Explainer]({{ site.baseurl }}/contents/en/chapter08/08_02_Transformer_Explainer/).

---

## 4. Code Snippet (equation-facing)

Minimal shapes for one Pre-LN encoder layer:

```python
import torch
import torch.nn as nn

class TinyEncoderLayer(nn.Module):
    def __init__(self, d_model=64, n_heads=4, d_ff=128):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x, key_padding_mask=None):
        # x: (B, L, d)
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + a
        h = self.ln2(x)
        x = x + self.ff(h)
        return x

B, L, d = 2, 10, 64
layer = TinyEncoderLayer(d)
y = layer(torch.randn(B, L, d))
print(y.shape)  # (2, 10, 64)
```

Full from-scratch modules appear in the implementation lessons.

---

## 5. Related Concepts

- **Seq2seq RNNs** — same encode/decode idea; Transformer replaces recurrence with attention.  
- **Convolution** — fixed local kernels vs dynamic global mixing.  
- **Residual nets** — depth without gradient death.  
- **Pretraining paradigms** — MLM vs CLM vs span corruption (T5).  
- **Vision Transformer** — image patches as tokens; same encoder math.

---

## 6. Fundamental Papers

1. [Vaswani et al., 2017 — Attention Is All You Need](https://arxiv.org/abs/1706.03762) — original architecture.  
2. [Devlin et al., 2019 — BERT](https://arxiv.org/abs/1810.04805) — bidirectional encoder pretraining.  
3. [Radford et al., 2019 — GPT-2](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) — large causal LMs + zero-shot.  
4. [Dosovitskiy et al., 2021 — ViT](https://arxiv.org/abs/2010.11929) — Transformers for images.  
5. [Phuong & Hutter, 2022 — Formal Algorithms for Transformers](https://arxiv.org/abs/2207.09238) — precise reference definitions.

---

## 7. Common Pitfalls and Tricks

- Forgetting **positional** information → order-blind model.  
- Causal mask with **0** instead of **−∞** before softmax → future leakage.  
- Missing **pad** masks in batched training.  
- Omitting $$1/\sqrt{d_k}$$ at large width.  
- Confusing **Post-LN vs Pre-LN** when porting recipes (learning rates differ).  
- **Trick:** unit-test causal attention with `triu(weights,1)≈0`.  
- **Trick:** start with a 2-layer tiny model before scaling depth/width.

---

## 8. Key Takeaways

1. A Transformer layer is **attend (communicate) + FFN (compute)** with residual/norm.  
2. **Masks** define the product family: bidirectional, causal, or cross.  
3. **Positional encodings** fix order blindness of pure attention.  
4. Encoder/decoder stacks compose the same layer types into translation or other seq2seq systems.  
5. BERT/GPT/ViT are mask + objective + data choices on top of this template.

Next: implement these blocks carefully in **08-01-02**.

<!-- video-references -->

## Video references

Some figures in this lesson are screenshots from the following videos (Machine Learning Thực Chiến). URLs kept for attribution and further viewing:

- [Attention in Transformers (Self, Masked, Cross, Multi-Head)](https://www.facebook.com/reel/1007473105556936)
- [Position Encoding in Transformers (step by step)](https://www.facebook.com/reel/1306224801415127)

## Video tham khảo

- **xem trước** [Transformers, the tech behind LLMs &#124; Deep Learning Chapter 5](https://www.youtube.com/watch?v=wjZofJX0v4M) — 3Blue1Brown, English. Embeddings, attention, MLP, softmax, and temperature are the theory lesson's pieces.
- [Attention in transformers, step-by-step &#124; Deep Learning Chapter 6](https://www.youtube.com/watch?v=eMlx5fFNoYc) — 3Blue1Brown, English. The attention step inside that block, at the resolution the math section needs.
- [Positional embeddings in transformers EXPLAINED &#124; Demystifying positional encodings.](https://www.youtube.com/watch?v=1biZfFLPRSY) — AI Coffee Break with Letitia, English. Positional encodings, the piece a bag of tokens otherwise lacks.
- [Transformer và Self-Attention hoạt động như thế nào? Giải thích AI phía sau ChatGPT cực dễ hiểu](https://www.facebook.com/share/v/1CxzUzkYuP/?mibextid=wwXIfr) — Machine Learning Thực Chiến, Vietnamese. Walks through tokenization, embeddings, positional encoding, Q/K/V self-attention and multi-head attention, then trains a Transformer for sentiment classification on the IMDb movie-review dataset (Section 3.4).
