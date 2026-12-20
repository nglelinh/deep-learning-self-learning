---
layout: post
title: 26-04 Serving and Efficiency for LLMs
chapter: '26'
order: 5
owner: Deep Learning Course
lang: en
categories:
- chapter26
---

You can pay $2 million once to train an LLM, and then pay $20 million every year to serve it to users. Serving efficiency is governed by a stark hardware split: **prefill** processes your entire prompt in one giant parallel matrix–matrix multiplication (compute-bound, sets Time-To-First-Token), while **decode** generates one token at a time using matrix–vector multiplications that haul the entire model + KV cache across GPU HBM every step (memory-bandwidth-bound, sets tokens/second). Every serving knob—continuous batching, PagedAttention, quantization, and speculative decoding—directly attacks one side of that roofline.

## Key ideas: Systems Engineering of LLM Serving

- **Part 1 — Prefill vs. Decode Roofline Physics**: Computes arithmetic intensity (FLOPs / Byte) to explain why batch-size-1 decode leaves $$>95\%$$ of GPU Tensor Cores idle waiting on HBM memory bandwidth.
- **Part 2 — Continuous Batching & PagedAttention**: Eliminates padding waste by inserting new requests at iteration boundaries and allocating KV cache in non-contiguous memory pages (like OS virtual memory) to boost throughput $$3\times$$–$$10\times$$.
- **Part 3 — Sampling Controls (Temperature, Top-$$k$$, Top-$$p$$)**: Reshapes the output softmax distribution at decode time to trade deterministic precision against creative diversity.
- **Part 4 — Optimization Hierarchy (Before Distilling)**: Prioritizes cheap, lossless or near-lossless serving wins (prefix caching, FP8/INT4 quantization, speculative decoding) before investing in full model distillation.

### Worked example: Applying Temperature, Top-$$k$$, and Nucleus (Top-$$p$$) Sampling

Suppose the LM head emits logits $$z = [3.0,\; 2.0,\; 1.0,\; -1.0]$$ for four candidate tokens `[A, B, C, D]`.

1. **Standard softmax at $$T = 1.0$$**:
   $$e^3 = 20.09,\quad e^2 = 7.39,\quad e^1 = 2.72,\quad e^{-1} = 0.37 \implies Z = 30.57.$$
   $$p = [65.7\%,\; 24.2\%,\; 8.9\%,\; 1.2\%].$$
2. **Apply Nucleus (Top-$$p$$) with $$p_{\text{thresh}} = 0.85$$**:
   - Cumulative mass: `A` ($$65.7\% < 85\%$$), `A + B` ($$65.7\% + 24.2\% = 89.9\% \ge 85\%$$).
   - Keep only `{A, B}` and drop `{C, D}`!
   - Renormalized probabilities: $$p'(A) = \frac{65.7}{89.9} = 73.1\%$$, $$\; p'(B) = \frac{24.2}{89.9} = 26.9\%$$.
3. **Compare with low temperature $$T = 0.5$$** (scaled logits $[6.0, 4.0, 2.0, -2.0]$):
   $$e^6 / (e^6 + e^4 + e^2 + e^{-2}) = 403.4 / 465.4 = 86.7\%$$ on `A`—sharpening the distribution dramatically.
4. **Takeaway**: Top-$$p$$ dynamically adapts candidate count (keeping 1 token when the model is confident, 10+ when genuinely open-ended), whereas temperature globally sharpens or flattens every step.

# Serving and Efficiency for LLMs

A pretrained, instructed, aligned decoder is still expensive **per generated token**. Training is a one-off (or rare) bill; serving is the bill that scales with users. This lesson lists the knobs you should name before you reach for distillation.

The compression math — quantization grids, pruning scores, classical KD — stays in **Chapter 23**. The LLM-specific recipes (GPTQ, AWQ, GGUF, speculative decoding) are in **23-99**. Here we only answer: *what is expensive at decode time, and when is a smaller student the right next step?*

## 1. Prefill vs decode

<div class="reel-video" style="text-align:center;margin:1.5rem 0;">
<video controls playsinline preload="metadata" style="width:100%;max-width:360px;height:auto;aspect-ratio:9/16;border-radius:8px;background:#060b18;" src="{{ site.baseurl }}/public/videos/reels/kvcache-isometric-serving.mp4"></video>
</div>

64-second narrated visual walkthrough (Vietnamese voiceover): contrasting parallel compute-bound Prefill against sequential memory-bandwidth-bound Decode, showing how KV Cache reuses past Keys and Values to cut per-step cost from $$O(T^2)$$ to $$O(T)$$, and animating growing 3D isometric GQA + PagedAttention KV Cache blocks.

Autoregressive generation has two phases:

**Prefill.** The full prompt (system + history + user + retrieved text) is consumed in parallel. You pay attention over the prompt length once and write a **KV-cache**: for each layer and each prompt token, store the key and value vectors.

**Decode.** You emit one new token at a time. Without a cache you would recompute attention from scratch on the growing prefix (roughly $$O(t^2)$$ work by step $$t$$). With a cache you append one new $$k,v$$ and attend against the stored prefix — about $$O(t)$$ attention work per new token, plus the MLP.

That is the same KV-cache already named in **08-99**. Serving systems (vLLM, SGLang, llama.cpp) are mostly: *manage many caches, batch the matrix multiplies, and overlap I/O*.

Memory, not just FLOPs, often dominates. The cache for a long conversation is

$$\mathrm{bytes} \approx 2 \cdot L \cdot n_{\mathrm{layers}} \cdot n_{\mathrm{kv\_heads}} \cdot d_{\mathrm{head}} \cdot b$$

(the factor 2 is keys and values; $$b$$ is bytes per element; grouped-query attention shrinks $$n_{\mathrm{kv\_heads}}$$). This is why long context is a **product** decision, not only a quality decision.

```mermaid
flowchart LR
  prefill["Prefill prompt"] --> kv["Write K,V for every prompt token"]
  kv --> d1["Decode token t"]
  d1 --> app["Append one new K,V"]
  app --> d2["Decode token t+1"]
  d2 --> lin["Cache length grows as O of n"]
```

GQA / MQA (**26-07**, **07-99**) shrink $$n_{\mathrm{kv\_heads}}$$. FlashAttention does **not** shrink the cache; it shrinks the IO of computing attention against that cache (tiling + online softmax, **26-01** / **26-07**). Order-of-magnitude training FLOPs and the “weights + KV” memory identity are in **26-07**.

## 2. Batching and packing

A single decode step is a skinny matmul: batch 1, sequence 1, huge weights. GPUs want fat matmuls. **Continuous batching** (iteration-level scheduling; the vLLM picture) keeps the device busy by admitting a new request when another request finishes a sequence, instead of waiting for a static batch to complete. **Sequence packing** is the training-time cousin: concatenate short documents inside one window and mask so tokens do not attend across a document boundary. Same idea — do not pay for padding you will ignore.

Prefill of a shared system prompt can be computed once and **prefix-cached**. That is batching in time rather than across users.

## 3. Sampling: temperature, top-$$k$$, top-$$p$$

Decode is not always $$\arg\max$$. Given logits $$z$$,

$$p_i^{(T)} = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}.$$

$$T \to 0$$ is greedy; $$T = 1$$ is the trained distribution; $$T > 1$$ flattens (more surprise, more breakage). **Top-$$k$$** zeroes every logit outside the $$k$$ largest, then renormalizes. **Nucleus / top-$$p$$** ([Holtzman et al., 2020](https://arxiv.org/abs/1904.09751)) keeps the *smallest* set of tokens whose cumulative probability is at least $$p$$, then renormalizes. Temperature changes *shape*; top-$$k$$ / top-$$p$$ change *support*. They compose: scale by $$T$$, truncate, then sample.

Do not confuse this $$T$$ with the distillation temperature in **26-05**. Same algebra; different job (decode diversity vs soft teacher).

## 4. Speculative decoding (draft + verify)

[Leviathan et al., 2023](https://arxiv.org/abs/2211.17192) (and parallel work) use a cheap **draft** model to propose several tokens; the large **target** verifies that prefix in one parallel forward. Tokens the target would have sampled are accepted; at the first disagreement you resample from the *adjusted* target distribution and drop the rest of the draft. Implemented correctly, the output law is the target’s, not the draft’s. You spend extra draft FLOPs to buy target forwards.

```mermaid
sequenceDiagram
  participant Draft as Draft model
  participant Target as Target model
  Draft->>Draft: Propose k tokens
  Draft->>Target: Hand over the draft prefix
  Target->>Target: Parallel verify of the prefix
  Target->>Draft: Accept a prefix plus one resample
```

This is a *serving* trick, not a new trained student. If you need a smaller architecture, that is distillation (**26-05**).

## 5. Quantization is the first cheap win

Storing weights in 16-bit instead of 32-bit, then 8-bit or 4-bit, cuts memory and can cut bandwidth-bound decode time. Chapter 23 gives the rounding picture; **23-99** names GPTQ / AWQ / GGUF as the recipes people actually run on 7B–70B decoders.

Quantization **does not** train a new model. It approximates the same $$\theta$$ with fewer bits. Use it when:

- you own or may redistribute that checkpoint,
- quality drop is acceptable after a quick eval,
- you need the *same* behavior at lower RAM (laptops, a single GPU, edge).

If 4-bit still misses a latency or cost target, you need fewer layers/width or fewer active parameters (MoE routing — also in 23-99) — or a **student**.

## 6. Other serving levers (so you do not overfit on distillation)

- **Prompt caching / prefix sharing.** Many requests share a system prompt; reuse that prefill (section 2).
- **Retrieval vs long context.** Stuffing a book into $$L$$ is often slower and worse than retrieving (18-99).
- **Adapters (LoRA / QLoRA).** Specialize without serving a full extra copy of every expert (Chapter 15 optional).
- **Accounting.** If you need $$N$$, activation size, or $$C \approx 6NT$$, open **26-07** rather than guessing.

None of these *transfer knowledge into a smaller architecture*. They make the teacher cheaper to run.

## 7. When to distill

Reach for distillation (**26-05**) when at least one of these is true:

1. **Architecture must shrink.** Quantization cannot delete layers. A 70B teacher that must become a 7–8B (or a mobile) student needs a new $$\theta$$.
2. **You want a cheaper product tier** with similar *behavior*, not a bit-exact clone — in-house, on a teacher you are allowed to train from.
3. **You will fine-tune many specialists.** Distill a general student once, then LoRA each specialist.
4. **White-box internals are available** and you care about matching hidden states or token distributions, not only text.

Do **not** distill first if you have not tried 4-bit weights, a sane context limit, and batching. Distillation is a training project; quantization is often a conversion flag.

Also do not distill a teacher you are not licensed or contracted to train from. The next lesson separates ordinary in-house / open-license distillation from harvesting an API you do not control.

## Further reading

- Leviathan et al., 2023. [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192).
- Holtzman et al., 2020. [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751) (nucleus sampling).
- Kwon et al., 2023. [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180).
- Topic-map inspiration (not quoted): [Alisa’s Book of LLMs](https://alisawuffles.notion.site/alisa-s-book-of-llms).

## Key takeaways

- Decode cost = MLP + attending over a growing **KV-cache** ($$O(n)$$ memory in the cached length).
- Continuous batching / packing fill the GPU; speculative decoding is draft + parallel verify.
- Temperature reshapes $$p$$; top-$$k$$ / top-$$p$$ cut support. Same $$T$$ algebra as KD, different job.
- Quantization and batching are the default efficiency tools (Chapter 23 / 23-99).
- Distillation is the tool for a *new, smaller* network that *imitates* a teacher.
- Decide “cache / quantize / retrieve” before “train a student.”

## Video tham khảo

- **xem trước** [Faster LLMs: Accelerate Inference with Speculative Decoding](https://www.youtube.com/watch?v=VkWlLSTdHs8) — IBM Technology, English. Speculative decoding is the draft-and-verify speedup this lesson explains.
- [How LLMs survive in low precision &#124; Quantization Fundamentals](https://www.youtube.com/watch?v=qoQJq5UwV1c) — Julia Turc, English. Quantization, the lesson's first cheap serving win.
- [Let's build GPT: from scratch, in code, spelled out.](https://www.youtube.com/watch?v=kCc8FmEb1nY) — Andrej Karpathy, English. Temperature sampling is implemented in this build; the lesson contrasts it with top-k and top-p. The video is long; the sampling section is the relevant part.
