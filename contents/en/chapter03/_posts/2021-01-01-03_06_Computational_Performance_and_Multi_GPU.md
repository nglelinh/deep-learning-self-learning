---
layout: post
title: 03-06 Computational Performance and Multi-GPU Training
chapter: '03'
order: 15
owner: "Deep Learning Course"
lang: en
categories:
  - chapter03
---

Training throughput depends not only on a model's FLOP count, but also on graph compilation, asynchronous CPU–GPU execution, and how computation and gradients are distributed across multiple GPUs.

## 1. Imperative Execution vs. Graph Compilation (Hybridization)

- **Imperative (eager) execution:** executes each Python line immediately, simplifying debugging at the cost of Python dispatch overhead and limited cross-operator optimization.
- **Graph compilation (symbolic):** captures a computation graph ahead of execution, enabling operator fusion (fewer HBM reads/writes) and eliminating Python interpreter bottlenecks. Modern PyTorch provides `torch.compile(model)` to compile eager models without rewriting code.

## 2. Asynchronous Execution and Automatic Parallelism

When executing on a GPU, the CPU frontend enqueues kernels onto CUDA streams and returns immediately to prepare subsequent operations. Synchronization occurs only when host code reads a device value (e.g., `loss.item()` or `torch.cuda.synchronize()`). Practical consequences:

- Avoid calling `.item()` on every training step inside tight loops.
- Use `DataLoader(..., num_workers>0, pin_memory=True)` to overlap host data loading with GPU compute.

## 3. Data Parallelism Across Multiple GPUs

With $$K$$ GPUs, **data parallelism** replicates the model on every device and partitions each global mini-batch of size $$B$$ into $$K$$ micro-batches of size $$B/K$$:

1. **Scatter:** send each shard $$\mathcal{B}_k$$ to GPU $$k$$.
2. **Local forward/backward:** each GPU computes its local gradient $$\mathbf{g}_k = \nabla_\theta L(\theta; \mathcal{B}_k)$$.
3. **Gradient synchronization (All-Reduce):** average gradients across all GPUs:

$$
\bar{\mathbf{g}} = \frac{1}{K}\sum_{k=1}^K \mathbf{g}_k,
$$

then apply the identical optimizer update on every replica.

In PyTorch, **DistributedDataParallel (DDP)** runs one process per GPU, communicates via NCCL ring all-reduce, and overlaps gradient communication with the backward pass in parameter buckets, scaling far better than single-process `nn.DataParallel`.

## 4. Parameter Servers vs. Collective All-Reduce

| Property | Parameter Server | Collective All-Reduce (DDP / NCCL) |
| :--- | :--- | :--- |
| Architecture | Workers compute gradients; servers store and update weights | Symmetric peer-to-peer ring/tree collectives |
| Synchronization | Supports synchronous or asynchronous updates (stale gradients) | Strictly synchronous; mathematically identical to batch size $$B$$ |
| Communication volume | Bottlenecked at server links unless sharded | $$2\frac{K-1}{K}\vert\theta\vert$$ per step (nearly constant in $$K$$) |
| Typical use | Large-scale recommender systems with sparse embedding tables | Training CNNs, Transformers, and LLMs on GPU clusters |

## 5. Concise PyTorch DDP Example

```python
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

def train_ddp_step(rank: int, world_size: int):
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

    model = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 10)).to(rank)
    ddp_model = DDP(model, device_ids=[rank])
    opt = torch.optim.AdamW(ddp_model.parameters(), lr=1e-3)

    x = torch.randn(32, 128, device=rank)
    y = torch.randint(0, 10, (32,), device=rank)

    opt.zero_grad()
    loss = nn.functional.cross_entropy(ddp_model(x), y)
    loss.backward()   # Automatically all-reduces gradients across GPUs
    opt.step()
    dist.destroy_process_group()
```

> **Further reading:** For models that exceed single-GPU memory, see **26-10 CS336 (2/5): Systems and Performance — GPU/TPU, Kernels, Triton & Parallelism**, which covers HBM/SRAM memory hierarchy, **ZeRO / FSDP** state sharding, **Tensor Parallelism**, and **Pipeline Parallelism**.

## References

- Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. (2023). *Dive into Deep Learning*, Chapter 13 (Computational Performance).
- Li, M. et al. (2014). *Scaling Distributed Machine Learning with the Parameter Server*. OSDI.
