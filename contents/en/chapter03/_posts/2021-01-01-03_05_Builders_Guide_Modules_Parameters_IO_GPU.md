---
layout: post
title: "03-05 Builders' Guide: Modules, Parameters, File I/O, and GPUs"
chapter: '03'
order: 14
owner: "Deep Learning Course"
lang: en
categories:
  - chapter03
---

Once a network goes beyond a flat chain of layers, modular composition, parameter management, lazy initialization, checkpoint I/O, and explicit device placement determine how cleanly models scale and reproduce.

## 1. Layers and Modules (`nn.Module`)

In PyTorch, individual layers, composite blocks, and full networks all subclass `nn.Module`. A minimal subclass defines:

- `__init__`: declares submodules and learnable parameters (`nn.Parameter`).
- `forward(self, x)`: specifies the forward computation with arbitrary Python control flow (branching, loops, residual skips, or parameter sharing).

`nn.Sequential` is a convenience container for straight chains, whereas custom `nn.Module` subclasses handle multi-branch or stateful topologies cleanly.

## 2. Parameter Management and Tying

- **Inspection:** `model.named_parameters()` iterates over all trainable tensors with hierarchical names; `model.state_dict()` returns both parameters and persistent buffers (such as BatchNorm running statistics).
- **Custom initialization:** `model.apply(init_fn)` recursively initializes submodules by layer type (e.g., Xavier or He initialization).
- **Parameter tying:** reusing the same module instance multiple times inside `forward` shares its weights; autograd accumulates gradients from every use into the same `.grad` tensor.

## 3. Lazy Initialization

Computing the flattened input dimension between a convolutional trunk and a dense head by hand is error-prone. Lazy modules such as `nn.LazyLinear` and `nn.LazyConv2d` defer weight allocation until the first forward pass, inferring input dimensions automatically from the incoming tensor shape.

## 4. Custom Layers

Custom layers fall into two categories:

1. **Parameter-free layers:** implement only `forward` (e.g., centering activations along the feature dimension).
2. **Parameterized layers:** wrap trainable tensors in `nn.Parameter(...)` so PyTorch registers them in `parameters()` and tracks gradients.

## 5. Saving and Loading Models (File I/O)

Standard practice saves `state_dict()` rather than pickling the full Python object, keeping checkpoints decoupled from file paths and class definitions:

- **Inference weights:** `torch.save(model.state_dict(), "weights.pt")`.
- **Training checkpoints:** store `model.state_dict()`, `optimizer.state_dict()`, epoch index, and best validation metric so training resumes cleanly.

## 6. GPU Execution

All operands of a PyTorch operation must reside on the same device. Define a `device` object once, move the model and each mini-batch with `.to(device)`, and avoid unnecessary host-to-device synchronization inside the inner loop because PCIe transfer bandwidth is orders of magnitude lower than GPU memory (HBM) bandwidth.

## 7. Complete Example

```python
import torch
import torch.nn as nn

class CenteredLinear(nn.Module):
    """Custom layer that centers inputs along the last axis before a linear map."""
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(in_features, out_features) * (in_features ** -0.5))
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_centered = x - x.mean(dim=-1, keepdim=True)
        return x_centered @ self.weight + self.bias

class FlexibleMLP(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.in_proj = nn.LazyLinear(64)          # Lazy initialization infers in_features
        self.shared = CenteredLinear(64, 64)      # Shared weights across two residual blocks
        self.head = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.in_proj(x))
        h = torch.relu(self.shared(h)) + h
        h = torch.relu(self.shared(h)) + h
        return self.head(h)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = FlexibleMLP(num_classes=5).to(device)

# Dummy pass materializes lazy parameters before inspection or saving
dummy = torch.randn(4, 16, device=device)
_ = model(dummy)

torch.save({"model": model.state_dict()}, "/tmp/flexible_mlp.pt")
ckpt = torch.load("/tmp/flexible_mlp.pt", map_location=device, weights_only=True)
model.load_state_dict(ckpt["model"])
```

## References

- Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. (2023). *Dive into Deep Learning*, Chapter 6 (Builders' Guide).
