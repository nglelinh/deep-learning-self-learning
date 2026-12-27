---
layout: post
title: 09-03 Weight Decay and L2 Regularization
chapter: '09'
order: 8
owner: "Deep Learning Course"
lang: en
categories:
  - chapter09
---

**Weight decay** is the most widely used mechanism for controlling model complexity in neural network training. By constraining weight norms, it limits a network's ability to fit noise in the training data.

## 1. The $$L_2$$-Penalized Objective

Rather than minimizing empirical risk $$L(\mathbf{w}, b)$$ alone, we add a squared Euclidean ($$L_2$$) norm penalty controlled by $$\lambda \ge 0$$:

$$
L_{\text{reg}}(\mathbf{w}, b) = L(\mathbf{w}, b) + \frac{\lambda}{2}\Vert \mathbf{w} \Vert_2^2.
$$

Bias terms $$b$$ and 1D normalization scales (BatchNorm/LayerNorm) are normally excluded from weight decay because they do not increase curvature with respect to input features.

## 2. Update Rule and Interpretations

### 2.1 Under SGD
Since $$\nabla_{\mathbf{w}}\left(\frac{\lambda}{2}\Vert \mathbf{w} \Vert_2^2\right) = \lambda \mathbf{w}$$, the SGD update with learning rate $$\eta$$ becomes

$$
\mathbf{w}_{t+1} = \mathbf{w}_t - \eta\left(\nabla_{\mathbf{w}} L(\mathbf{w}_t) + \lambda \mathbf{w}_t\right) = (1 - \eta\lambda)\mathbf{w}_t - \eta \nabla_{\mathbf{w}} L(\mathbf{w}_t).
$$

Each coordinate is shrunk by the factor $$(1 - \eta\lambda) < 1$$ at every step, giving rise to the name *weight decay*.

### 2.2 Geometric and Bayesian Views
- **Constrained optimization:** by Lagrange duality, minimizing the penalized loss is equivalent to minimizing $$L(\mathbf{w})$$ over the ball $$\Vert \mathbf{w}\Vert_2^2 \le C(\lambda)$$.
- **MAP estimation:** the quadratic penalty corresponds to an isotropic zero-mean Gaussian prior $$\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \sigma_w^2 \mathbf{I})$$ with $$\lambda \propto 1/\sigma_w^2$$ under Maximum A Posteriori estimation.

## 3. $$L_2$$ Penalty vs. Decoupled Weight Decay (Adam vs. AdamW)

For plain SGD, $$L_2$$ regularization and weight decay are identical. For adaptive optimizers such as **Adam** (which divides updates by $$\sqrt{\hat{\mathbf{v}}_t} + \varepsilon$$), they diverge:

- **Adam with $$L_2$$ penalty:** $$\lambda \mathbf{w}_t$$ is folded into the gradient and scaled down by $$\sqrt{\hat{\mathbf{v}}_t}$$, weakening regularization on weights with large historical gradients.
- **AdamW (Decoupled Weight Decay):** applies shrinkage directly to the parameters outside the adaptive denominator:

$$
\mathbf{w}_{t+1} = (1 - \eta\lambda)\mathbf{w}_t - \eta \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \varepsilon}.
$$

Decoupling improves generalization and makes $$\lambda$$ easier to tune independently of the learning rate schedule.

## 4. Standard PyTorch Implementation (Parameter Groups)

```python
import torch
import torch.nn as nn

def configure_optimizer(model: nn.Module, lr: float = 1e-3, weight_decay: float = 0.01):
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # Exclude biases and 1D normalization parameters from weight decay
        if param.ndim < 2 or name.endswith("bias"):
            no_decay.append(param)
        else:
            decay.append(param)
    return torch.optim.AdamW([
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=lr)
```

## References

- Loshchilov, I., & Hutter, F. (2019). *Decoupled Weight Decay Regularization* (AdamW). ICLR.
- Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. (2023). *Dive into Deep Learning*, Section 3.7 (Weight Decay).
