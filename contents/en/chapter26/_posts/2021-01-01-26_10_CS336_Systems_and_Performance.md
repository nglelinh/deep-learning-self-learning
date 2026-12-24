---
layout: post
title: "26-10 CS336 (2/5): Performance Optimization — GPUs/TPUs, Kernels, Triton & Parallelism"
chapter: '26'
order: 11
owner: Deep Learning Course
lang: en
categories:
- chapter26
---

# Stanford CS336 (2/5): Systems and Performance Optimization for LLMs

Once a Transformer is mathematically correct (lesson **26-09**), the next phase of **[Stanford CS336 (Spring 2026)](https://cs336.stanford.edu/)** (Lectures 5–8 & Assignment 2: Systems) focuses on hardware efficiency. A naive PyTorch implementation can run $$5\times$$ to $$20\times$$ slower than a systems-engineered version—burning millions of dollars of compute for the exact same loss curve.

<div class="textbook-objectives" markdown="1">
**Learning Objectives (Lectures 5–8 & Assignment 2: Systems):**
- Understand **GPU** (SMs, Tensor Cores, SRAM vs. HBM) and **TPU** (Systolic Arrays / MXU) memory hierarchies, and apply the **Roofline model** to distinguish *compute-bound* from *memory-bound* operators.
- Master **Operator Fusion**, block-level **Triton** kernels, and how **FlashAttention-2** eliminates $$O(S^2)$$ HBM materialization via SRAM tiling and *online softmax*.
- Analyze distributed training strategies (**DDP**, **ZeRO-1/2/3 / FSDP**, **Tensor Parallelism**, **Pipeline Parallelism**, **Context/Expert Parallelism**) and their collective communication costs (`All-Reduce`, `Reduce-Scatter`, `All-Gather`).
</div>

## 1. Opening Problem

An NVIDIA H100 SXM5 delivers roughly $$989\text{ TFLOP/s}$$ in `BF16`, yet its HBM3 memory bandwidth is $$3.35\text{ TB/s}$$. For every byte fetched from HBM, the Tensor Cores can perform nearly $$300$$ floating-point operations. Consequently, element-wise operations like `RMSNorm`, `Softmax`, or `SiLU`—if executed as separate PyTorch calls—leave the GPU spending over 95% of its time **stalled on memory traffic**.

Moreover, scaling to $$70\text{B}$$ or $$405\text{B}$$ parameters far exceeds the memory capacity of any single accelerator.

**Question:** How do we design fused GPU kernels and multi-device parallelism schemes to turn memory-bound bottlenecks into high-MFU (*Model FLOPs Utilization*) training runs?

## 2. Intuition and Exploration

<img src="{{ site.baseurl }}/img/chapter_img/chapter26/cs336_02_systems_parallelism_en.svg" alt="GPU memory hierarchy (HBM vs SRAM), FlashAttention-2 tiling, and 3D distributed parallelism (FSDP, TP, PP)" style="max-width: 100%; height: auto;" />

*Figure: GPU memory hierarchy with FlashAttention-2 SRAM tiling (left) and 3D distributed training parallelism across DP/FSDP, TP, and PP (right).*

- **The memory hierarchy dictates speed:** On-chip **SRAM** (tens of MB total, $$\sim 19\text{–}33\text{ TB/s}$$) is an order of magnitude faster than **HBM** (80–192 GB, $$3.35\text{–}8\text{ TB/s}$$). **TPUs** take this further with **systolic arrays (MXUs)** that stream activations directly between adjacent multiply–accumulate units without intermediate register file traffic, excelling at large regular matrix multiplications.
- **Operator fusion and Triton:** Running `y = SiLU(x @ W1) * (x @ W3)` eagerly reads and writes intermediate tensors to HBM at every step. **Triton** exposes block-level programming in Python so intermediate results stay entirely in SRAM and are written back to HBM once.
- **FlashAttention-2 (core of Assignment 2):** Instead of materializing the $$N \times N$$ attention matrix $$S = QK^\top$$ in HBM, FlashAttention tiles $$Q, K, V$$ into SRAM-sized blocks and updates the softmax normalizer incrementally (*online softmax*). The output is **mathematically exact**, yet memory drops from $$O(N^2)$$ to $$O(N)$$ with $$2\text{–}4\times$$ wall-clock speedups.
- **Five dimensions of parallelism (5D Parallelism):**
  1. **Data Parallelism (DP/DDP):** Replicate the model across $$P$$ GPUs, shard batches, and synchronize gradients via `All-Reduce`.
  2. **ZeRO / FSDP:** Shard the $$16N$$-byte static state across GPUs—optimizer states (ZeRO-1), gradients (ZeRO-2), and parameters (ZeRO-3 / FSDP)—using `All-Gather` and `Reduce-Scatter`.
  3. **Tensor Parallelism (TP):** Split individual weight matrices (column-parallel followed by row-parallel) across NVLink-connected GPUs within a single node.
  4. **Pipeline Parallelism (PP):** Assign consecutive layers to different nodes; use **1F1B micro-batching** to shrink idle *pipeline bubbles*.
  5. **Context Parallelism (CP) & Expert Parallelism (EP):** Shard sequence length $$S$$ (Ring Attention) and distribute MoE experts across devices (`All-to-All`).

## 3. Formal Definitions and Main Results

<div class="textbook-definition" markdown="1">
**Definition 1 (Arithmetic Intensity & Roofline Model).**
For a kernel executing $$F$$ FLOPs while transferring $$B$$ bytes between HBM and on-chip memory, its **arithmetic intensity** is:

$$
I = \frac{F}{B} \quad (\text{FLOPs/byte}).
$$

Given hardware peak compute $$\Pi_{\text{peak}}$$ (FLOP/s) and memory bandwidth $$\beta_{\text{mem}}$$ (bytes/s), attainable performance satisfies:

$$
\Pi_{\text{attained}} \le \min\!\left(\Pi_{\text{peak}},\; I \cdot \beta_{\text{mem}}\right).
$$

The **ridge point** is $$I^* = \Pi_{\text{peak}} / \beta_{\text{mem}}$$. An operation is **memory-bound** if $$I < I^*$$ and **compute-bound** if $$I \ge I^*$$.
</div>

<div class="textbook-theorem" markdown="1">
**Result 1 (Online Softmax in FlashAttention).**
Given two score tiles $$s^{(1)}, s^{(2)}$$ with local maxima $$m_1 = \max(s^{(1)})$$, $$m_2 = \max(s^{(2)})$$ and local partition sums $$\ell_1 = \sum e^{s^{(1)} - m_1}$$, $$\ell_2 = \sum e^{s^{(2)} - m_2}$$, the merged statistics are updated exactly in one pass without reloading tile 1 from HBM:

$$
m_{\text{new}} = \max(m_1, m_2), \qquad \ell_{\text{new}} = e^{m_1 - m_{\text{new}}}\ell_1 + e^{m_2 - m_{\text{new}}}\ell_2,
$$

and the accumulated attention output updates as:

$$
O_{\text{new}} = \frac{e^{m_1 - m_{\text{new}}}\ell_1 \, O_1 + e^{m_2 - m_{\text{new}}}\ell_2 \, O_2}{\ell_{\text{new}}}.
$$

In the backward pass, only the log-sum-exp vector $$L \in \mathbb{R}^{N}$$ is stored; attention tiles are recomputed on-the-fly in SRAM.
</div>

<div class="textbook-statement" markdown="1">
**Result 2 (Per-GPU Static Memory Across ZeRO Stages on $$P$$ GPUs).**
For an $$N$$-parameter mixed-precision model (`BF16` weights $$2N$$, `BF16` gradients $$2N$$, `FP32` master weights + AdamW moments $$12N$$):

| Strategy | Static Memory per GPU | Communication Volume per Step |
|---|---|---|
| Standard DDP | $$16N$$ bytes | $$2N$$ (`All-Reduce` gradients) |
| ZeRO-1 (shard optimizer) | $$4N + \frac{12N}{P}$$ bytes | $$2N$$ (`Reduce-Scatter` + `All-Gather`) |
| ZeRO-2 (shard optimizer + grads) | $$2N + \frac{14N}{P}$$ bytes | $$2N$$ |
| ZeRO-3 / FSDP (shard all) | $$\frac{16N}{P}$$ bytes | $$3N$$ (adds forward & backward weight `All-Gather`) |
</div>

## 4. Worked Examples and Computation

<div class="textbook-example" markdown="1">
**Example 1 (Roofline Ridge Point on NVIDIA H100 SXM5).**
With $$\Pi_{\text{peak}} = 989\text{ TFLOP/s}$$ (`BF16` Tensor Core) and $$\beta_{\text{mem}} = 3.35\text{ TB/s}$$:

1. **Ridge point:**

$$
I^* = \frac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx 295.2 \text{ FLOPs/byte}.
$$

2. **Square `BF16` matrix multiply $$(M \times M) \cdot (M \times M)$$ (2 bytes/element):**
   - $$F = 2M^3$$, $$B = 3 \cdot 2M^2 = 6M^2$$, so $$I = \frac{2M^3}{6M^2} = \frac{M}{3}$$.
   - Reaching the compute-bound regime ($$I \ge 295.2$$) requires $$M \ge 886$$. By contrast, batch-size-1 autoregressive decoding is a matrix–vector multiply with $$I \approx 1\text{ FLOP/byte} \ll 295.2$$, making it severely HBM-bandwidth bound.
</div>

<div class="textbook-example" markdown="1">
**Example 2 (Per-GPU Static Memory with ZeRO-3 for a $$70\text{B}$$ Model).**
For $$N = 70 \times 10^9$$ on $$P = 64$$ GPUs:
- Total static state: $$16N = 1{,}120\text{ GB}$$.
- **ZeRO-1:** $$4N + \frac{12N}{64} = 280 + 13.125 = 293.125\text{ GB}$$/GPU — still far above an $$80\text{ GB}$$ GPU.
- **ZeRO-3 / FSDP:** $$\frac{1120}{64} = 17.5\text{ GB}$$/GPU, leaving over $$60\text{ GB}$$ per GPU for activations and communication buffers.
</div>

## 5. Applications

- **CS336 Assignment 2 (Systems):** Students profile Transformer layers with PyTorch Profiler/Nsight, implement **FlashAttention-2 forward and backward in Triton**, and build bucketed DDP plus ZeRO-1 optimizer sharding from scratch.
- **Production cluster recipes:** Frontier runs (such as Llama 3 405B) combine **TP=8** inside each NVLink node ($$900\text{ GB/s}$$), **PP** and **FSDP/DP** across InfiniBand nodes, and communication–compute overlap to sustain $$40\text{–}55\%$$ MFU.

## 6. Exercises and Extensions

### Tier 1: Computational
1. Element-wise `FP32` vector addition $$z = x + y$$ of length $$n$$ performs $$n$$ FLOPs while reading two vectors and writing one ($$12n$$ bytes). Compute its arithmetic intensity $$I$$ and maximum attainable speed (in GFLOP/s) on a $$3\text{ TB/s}$$ GPU.

<details markdown="1">
<summary>Answer</summary>
$$I = \frac{n}{12n} = \frac{1}{12} \approx 0.0833\text{ FLOP/byte}$$. Maximum speed: $$\Pi \le \frac{1}{12} \times 3000 = 250\text{ GFLOP/s}$$—under $$0.03\%$$ of peak Tensor Core throughput.
</details>

### Tier 2: Conceptual
2. Why is FlashAttention-2 **faster** in wall-clock time than standard attention even though its backward pass performs **more FLOPs** (due to recomputing $$QK^\top$$)?

<details markdown="1">
<summary>Answer</summary>
Standard attention is heavily memory-bound: writing and reading the $$N \times N$$ score/probability matrices to HBM dominates runtime. Trading a modest number of extra on-chip FLOPs to eliminate gigabytes of HBM traffic yields a large net speedup.
</details>

### Tier 3: Analytical & Proofs
3. For a simple $$p$$-stage pipeline processing $$m$$ micro-batches, show that the pipeline bubble fraction is $$\frac{p - 1}{m + p - 1}$$ and derive the condition on $$m$$ to keep the bubble below $$10\%$$.

<details markdown="1">
<summary>Answer</summary>
Each stage executes $$2m$$ useful forward/backward micro-batch units over a total makespan of $$2(m + p - 1)$$ units, leaving $$2(p - 1)$$ idle units. Thus the bubble fraction is $$\frac{p - 1}{m + p - 1}$$. Setting this $$< 0.1$$ requires $$m > 9(p - 1)$$.
</details>

### Tier 4: Comparative & Critical Thinking
4. Why is **Tensor Parallelism (TP)** typically confined to a single NVLink node (e.g., 8 GPUs) rather than spanning multiple nodes over InfiniBand/Ethernet?

<details markdown="1">
<summary>Answer</summary>
TP requires two blocking `All-Reduce` synchronizations on the critical path of **every Transformer layer** (after Attention and after MLP). Only ultra-low-latency, high-bandwidth intra-node interconnects like NVLink ($$\sim 900\text{ GB/s}$$) can absorb this overhead without stalling the GPUs.
</details>

### Tier 5: Exploratory
5. At $$S = 1{,}000{,}000$$ tokens, even FlashAttention-2 exceeds single-GPU memory for activations and KV states. Investigate how **Ring Attention** (Context Parallelism) overlaps circular $$K, V$$ block transfers with local FlashAttention computation across devices.

## Summary

<div class="content-box summary-box textbook-block" markdown="1">
- **Roofline & Hardware:** Operations with $$I < \Pi_{\text{peak}} / \beta_{\text{mem}}$$ are HBM-bandwidth bound; LLM systems optimization maximizes data reuse in SRAM.
- **Kernels & Triton:** Operator fusion and **FlashAttention-2** (tiling + online softmax) cut attention memory from $$O(N^2)$$ to $$O(N)$$ and deliver $$2\text{–}4\times$$ speedups.
- **Parallelism:** Combining intra-node **TP**, **FSDP/ZeRO-3** ($$16N/P$$ static bytes/GPU), inter-node **PP** (1F1B), and **CP/EP** enables stable multi-thousand-GPU training.
</div>

## References

- Stanford CS336 (Spring 2026), [Lectures 5–8 & Assignment 2: Systems](https://cs336.stanford.edu/).
- Dao, [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691), 2023.
- Rajbhandari et al., [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054), 2020.
- Shoeybi et al., [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053), 2019.
