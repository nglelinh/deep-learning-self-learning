---
layout: post
title: "26-11 CS336 (3/5): Scaling and Evaluation — Scaling Laws, Inference & Evaluation"
chapter: '26'
order: 12
owner: Deep Learning Course
lang: en
categories:
- chapter26
---

# Stanford CS336 (3/5): Scaling Laws, Inference, and Evaluation

When a frontier training run costs tens of millions of dollars, guessing model size or token count at full scale is untenable. Module 3 of **[Stanford CS336 (Spring 2026)](https://cs336.stanford.edu/)** (Lectures 9–12 & Assignment 3: Scaling) addresses three quantitative pillars: **predicting performance before training (Scaling Laws)**, **optimizing generation throughput and latency (Inference)**, and **measuring real capability honestly (Evaluation)**.

<div class="textbook-objectives" markdown="1">
**Learning Objectives (Lectures 9–12 & Assignment 3: Scaling):**
- Master power-law **Scaling Laws** (Kaplan vs. Chinchilla), **IsoFLOP** curve fitting, and **inference-optimal over-training**.
- Analyze the two regimes of **Inference** (**Prefill** *compute-bound* vs. **Decode** *memory-bandwidth-bound*), compute **KV-Cache** budgets, and understand **Continuous Batching**, **PagedAttention**, **Speculative Decoding**, and quantization (`FP8`/`INT4`).
- Design rigorous **Evaluation** pipelines: relate perplexity to downstream benchmarks (**HELM**, **MMLU**, **GSM8K/MATH**, **HumanEval**), mitigate **LLM-as-a-Judge** biases, and detect *data contamination*.
</div>

## 1. Opening Problem

Suppose you are given a fixed compute budget of $$C = 10^{23}\text{ FLOPs}$$. You could train a $$100\text{B}$$ model on $$167\text{B}$$ tokens, a $$10\text{B}$$ model on $$1.67\text{T}$$ tokens, or an intermediate point. Once trained, the model must serve millions of daily requests at low latency and be evaluated fairly against competing systems.

**Question:** How should we allocate $$C$$ between $$N$$ and $$D$$, how do we engineer fast token generation at serving time, and how do we ensure benchmark scores reflect true generalization?

## 2. Intuition and Exploration

<img src="{{ site.baseurl }}/img/chapter_img/chapter26/cs336_03_scaling_inference_en.svg" alt="IsoFLOP curves with Chinchilla compute-optimal frontier and two-phase LLM inference anatomy (Prefill vs Decode)" style="max-width: 100%; height: auto;" />

*Figure: IsoFLOP curves tracing the Chinchilla compute-optimal frontier (left) and two-phase LLM inference comparing Compute-Bound Prefill vs. Memory-Bandwidth-Bound Decode (right).*

- **Scaling laws turn LLM training into predictive engineering:** By running controlled small-scale sweeps at compute budgets $$C_1 < C_2 < \dots < C_k$$ (tracing **IsoFLOP** valleys over $$N$$), we extrapolate the optimal parameter count $$N^*(C)$$, token count $$D^*(C)$$, and expected loss long before launching a flagship run.
- **Training-optimal vs. inference-optimal:** Chinchilla prescribes $$D^* \approx 20N$$ to minimize pretraining loss for a fixed *training* budget. Yet if a model will answer billions of queries after release (e.g., Llama 3 8B trained on $$15\text{T}$$ tokens, $$D/N \approx 1875$$), deliberately **over-training** a smaller model dramatically lowers total lifetime serving cost.
- **Inference has two starkly different regimes:**
  - **Prefill (prompt ingestion):** Processes all $$S_{\text{in}}$$ prompt tokens in parallel via large GEMMs—**compute-bound** (governs *Time-to-First-Token*, TTFT).
  - **Decode (autoregressive generation):** Generates one token per request per step while streaming all model weights and the **KV-Cache** from HBM—**memory-bandwidth-bound** (governs *Time-Per-Output-Token*, TPOT).
- **Evaluation is as hard as training:** Perplexity tracks distribution fit but does not guarantee reasoning or instruction following. Static leaderboards suffer from **test-set contamination** and **Goodhart's Law** (*when a measure becomes a target, it ceases to be a good measure*).

## 3. Formal Definitions and Main Results

<div class="textbook-theorem" markdown="1">
**Result 1 (Chinchilla Scaling Law — Hoffmann et al., 2022).**
Expected cross-entropy loss for an $$N$$-parameter model trained on $$D$$ tokens is modeled as:

$$
L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}},
$$

where $$E$$ is the irreducible entropy of natural text, and empirically $$\alpha \approx 0.34$$, $$\beta \approx 0.28$$. Minimizing $$L(N, D)$$ subject to $$C \approx 6ND$$ yields:

$$
N^*(C) \propto C^{a}, \qquad D^*(C) \propto C^{b}, \qquad a = \frac{\beta}{\alpha + \beta} \approx 0.45\text{–}0.50, \qquad b = \frac{\alpha}{\alpha + \beta} \approx 0.50\text{–}0.55.
$$

Taking $$a \approx b \approx 0.5$$ gives the **Chinchilla compute-optimal** rule of thumb:

$$
D^* \approx 20 N, \qquad N^* \approx \sqrt{\frac{C}{120}}, \qquad D^* \approx \sqrt{\frac{10 C}{3}}.
$$
</div>

<div class="textbook-definition" markdown="1">
**Definition 1 (KV-Cache Footprint & Decode Throughput Ceiling).**
For a decoder with $$L$$ layers, $$n_{\text{kv}}$$ KV heads, head dimension $$d_h$$, sequence length $$S$$, batch size $$B$$, and $$b$$ bytes per scalar (`BF16`: $$b=2$$; `FP8`: $$b=1$$), total **KV-Cache** memory (factor of $$2$$ for $$K$$ and $$V$$) is:

$$
M_{\text{KV}} = 2 \cdot L \cdot n_{\text{kv}} \cdot d_h \cdot S \cdot B \cdot b \quad (\text{bytes}).
$$

At decode batch size $$B = 1$$, generating one token requires loading at least the weights ($$bN$$ bytes) plus the KV-Cache from HBM bandwidth $$\beta_{\text{mem}}$$, bounding generation speed by:

$$
\text{tokens/s}_{\max} \le \frac{\beta_{\text{mem}}}{b N + M_{\text{KV}}}.
$$
</div>

<div class="textbook-definition" markdown="1">
**Definition 2 (Core Inference Accelerators).**
- **Continuous (Iteration-level) Batching:** Dynamically inserts and evicts sequences at every decode step rather than waiting for the longest sequence in a static batch.
- **PagedAttention (vLLM):** Stores KV blocks in non-contiguous virtual memory pages, eliminating fragmentation and enabling shared **prefix caching**.
- **Speculative Decoding:** A small draft model proposes $$\gamma$$ tokens quickly; the target model verifies all $$\gamma$$ tokens in one parallel forward pass (converting decode into prefill-like compute) with a rejection-sampling step that preserves the **exact target distribution**.
</div>

## 4. Worked Examples and Computation

<div class="textbook-example" markdown="1">
**Example 1 (Chinchilla Allocation for $$C = 10^{23}\text{ FLOPs}$$).**
Using $$C \approx 6ND$$ and $$D^* \approx 20N$$:

$$
120 (N^*)^2 = 10^{23} \implies N^* = \sqrt{\frac{10^{23}}{120}} \approx 2.89 \times 10^{10} \approx 28.9\text{B parameters},
$$

and optimal training tokens:

$$
D^* \approx 20 N^* \approx 5.77 \times 10^{11} \approx 577\text{B tokens}.
$$

To cut serving cost by $$\sim 4\times$$, one might instead over-train an $$N = 8\text{B}$$ model on $$D = \frac{10^{23}}{6 \times 8 \times 10^9} \approx 2.08\text{T}$$ tokens ($$D/N \approx 260$$).
</div>

<div class="textbook-example" markdown="1">
**Example 2 (KV-Cache & Decode Ceiling for a Llama-3 8B Configuration).**
Take $$N = 8\text{B}$$ in `BF16` ($$b = 2$$), $$L = 32$$, GQA with $$n_{\text{kv}} = 8$$, $$d_h = 128$$, $$S = 8192$$, $$B = 1$$:

1. **KV-Cache per request:**

$$
M_{\text{KV}} = 2 \times 32 \times 8 \times 128 \times 8192 \times 1 \times 2 \approx 1.074 \times 10^9 \text{ bytes} \approx 1.0 \text{ GiB}.
$$

(With standard MHA $$n_{\text{kv}} = 32$$, this would quadruple to $$4.0\text{ GiB}$$/request.)

2. **Decode ceiling on an H100 ($$\beta_{\text{mem}} = 3.35\text{ TB/s}$$):** Loading $$16\text{ GB}$$ of `BF16` weights plus $$1.07\text{ GB}$$ of KV-Cache ($$17.07\text{ GB}$$ total per token) yields:

$$
\text{tokens/s}_{\max} \le \frac{3350\text{ GB/s}}{17.07\text{ GB}} \approx 196 \text{ tokens/s}.
$$
</div>

## 5. Applications

- **CS336 Assignment 3 (Scaling):** Students query a compute-budgeted training API, run IsoFLOP sweeps, and fit scaling laws to predict optimal architecture and token budgets at much larger scales.
- **Holistic Evaluation (HELM — Stanford CRFM):** Modern evaluation tracks accuracy (*MMLU*, *MATH*, *SWE-bench*) alongside calibration, robustness, fairness, toxicity, efficiency, and n-gram / live-benchmark contamination audits.
- **Course links:** See [26-04 Serving and Efficiency]({{ site.baseurl }}/contents/en/chapter26/26_04_Serving_and_Efficiency/).

## 6. Exercises and Extensions

### Tier 1: Computational
1. A $$70\text{B}$$ model is quantized to `INT4` ($$b = 0.5$$ bytes/param). Ignoring KV-Cache, compute its theoretical single-stream ($$B = 1$$) decode ceiling on an H100 ($$\beta_{\text{mem}} = 3.35\text{ TB/s}$$).

<details markdown="1">
<summary>Answer</summary>
`INT4` weights occupy $$0.5 \times 70 = 35\text{ GB}$$. Maximum decode speed: $$\frac{3350}{35} \approx 95.7\text{ tokens/s}$$ (a $$4\times$$ bandwidth gain over `BF16`, while fitting on a single $$80\text{ GB}$$ GPU).
</details>

### Tier 2: Conceptual
2. Why does increasing batch size $$B$$ during inference sharply boost aggregate system throughput (tokens/s) while slightly increasing per-user latency?

<details markdown="1">
<summary>Answer</summary>
Each decode step loads the full $$bN$$ weight matrix from HBM once regardless of $$B$$. Amortizing that weight read across $$B$$ concurrent sequences raises arithmetic intensity roughly linearly with $$B$$, boosting aggregate throughput. However, reading $$B$$ KV-Caches and doing more compute per step slightly increases per-token latency (TPOT).
</details>

### Tier 3: Analytical & Proofs
3. Given $$L(N, D) = E + A N^{-\alpha} + B D^{-\beta}$$ subject to $$6 N D = C$$, use calculus/Lagrange multipliers to show that $$\alpha A (N^*)^{-\alpha} = \beta B (D^*)^{-\beta}$$ at the optimum, and deduce $$N^* \propto C^{\frac{\beta}{\alpha+\beta}}$$.

<details markdown="1">
<summary>Answer</summary>
Substituting $$D = \frac{C}{6N}$$ gives $$L(N) = E + A N^{-\alpha} + B \left(\frac{C}{6}\right)^{-\beta} N^{\beta}$$. Setting $$\frac{dL}{dN} = 0$$ yields $$-\alpha A N^{-\alpha-1} + \beta B \left(\frac{C}{6}\right)^{-\beta} N^{\beta-1} = 0$$. Multiplying by $$N$$ gives $$\alpha A N^{-\alpha} = \beta B D^{-\beta}$$, hence $$N^{\alpha+\beta} = \frac{\alpha A}{\beta B} \left(\frac{C}{6}\right)^{\beta} \implies N^* \propto C^{\frac{\beta}{\alpha+\beta}}$$.
</details>

### Tier 4: Comparative & Critical Thinking
4. What major biases affect **LLM-as-a-Judge** evaluations, and how can an evaluation pipeline mitigate them?

<details markdown="1">
<summary>Answer</summary>
Key biases include (1) *position bias* (favoring the first response), (2) *verbosity bias* (rewarding longer answers over concise ones), and (3) *self-enhancement bias* (favoring outputs from the same model family). Mitigations include randomized A/B position swapping, length-controlled win rates, explicit grading rubrics, and calibration against human expert agreement.
</details>

### Tier 5: Exploratory
5. With reasoning models spending thousands of tokens at inference time (*test-time compute scaling*), analyze the new three-way trade-off among pretraining compute, post-training RL compute, and per-query inference compute.

## Summary

<div class="content-box summary-box textbook-block" markdown="1">
- **Scaling Laws:** $$L(N,D) = E + A N^{-\alpha} + B D^{-\beta}$$; Chinchilla yields $$D^* \approx 20N$$ for compute-optimal training, while production models often over-train smaller weights for cheaper serving.
- **Inference:** Prefill is compute-bound and Decode is HBM-bandwidth bound; GQA/MLA, PagedAttention, Continuous Batching, Quantization, and Speculative Decoding unlock high throughput.
- **Evaluation:** Reliable evaluation combines multi-metric suites (HELM), contamination checks, and bias-controlled judging to resist Goodhart's Law.
</div>

## References

- Stanford CS336 (Spring 2026), [Lectures 9–12 & Assignment 3: Scaling](https://cs336.stanford.edu/).
- Hoffmann et al., [Training Compute-Optimal Large Language Models (Chinchilla)](https://arxiv.org/abs/2203.15556), 2022.
- Kwon et al., [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180), 2023.
- Leviathan, Kalman & Matias, [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192), 2023.
- Liang et al., [Holistic Evaluation of Language Models (HELM)](https://arxiv.org/abs/2211.09110), 2022.
