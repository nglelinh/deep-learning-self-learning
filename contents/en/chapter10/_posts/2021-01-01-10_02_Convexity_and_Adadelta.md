---
layout: post
title: 10-02 Convexity in Optimization and Adadelta
chapter: '10'
order: 7
owner: "Deep Learning Course"
lang: en
categories:
  - chapter10
---

Although deep neural network losses are generally non-convex, convex optimization theory establishes convergence rates, explains conditioning bottlenecks, and motivates adaptive methods such as **Adadelta**.

## 1. Convex Sets and Convex Functions

- **Convex set:** $$\mathcal{X} \subseteq \mathbb{R}^d$$ is convex if for all $$\mathbf{a}, \mathbf{b} \in \mathcal{X}$$ and $$\lambda \in [0, 1]$$,

$$
\lambda \mathbf{a} + (1 - \lambda)\mathbf{b} \in \mathcal{X}.
$$

- **Convex function:** $$f: \mathcal{X} \to \mathbb{R}$$ on a convex domain $$\mathcal{X}$$ is convex if for all $$\mathbf{x}, \mathbf{y} \in \mathcal{X}$$ and $$\lambda \in [0, 1]$$,

$$
f(\lambda \mathbf{x} + (1 - \lambda)\mathbf{y}) \le \lambda f(\mathbf{x}) + (1 - \lambda)f(\mathbf{y}).
$$

- **Jensen's inequality:** for any random variable $$X$$ and convex $$f$$, $$f(\mathbb{E}[X]) \le \mathbb{E}[f(X)]$$. This directly yields the non-negativity of KL divergence and the variational ELBO in Chapter 13.

## 2. First-Order, Second-Order, and Strong Convexity

For a twice-differentiable function $$f: \mathbb{R}^d \to \mathbb{R}$$:

1. **First-order condition:** $$f$$ is convex iff $$f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x})$$ for all $$\mathbf{x}, \mathbf{y}$$. Consequently, every local minimum is a global minimum.
2. **Second-order condition:** $$f$$ is convex iff its Hessian is positive semidefinite everywhere: $$\nabla^2 f(\mathbf{x}) \succeq \mathbf{0}$$.
3. **Strong convexity and smoothness:** if $$\mu \mathbf{I} \preceq \nabla^2 f(\mathbf{x}) \preceq L\mathbf{I}$$ with $$0 < \mu \le L$$, the condition number $$\kappa = L/\mu$$ governs gradient descent with step size $$\eta = 1/L$$:

$$
\Vert \mathbf{x}_t - \mathbf{x}^* \Vert_2^2 \le \left(1 - \frac{\mu}{L}\right)^t \Vert \mathbf{x}_0 - \mathbf{x}^* \Vert_2^2.
$$

Large $$\kappa$$ corresponds to narrow valleys where vanilla SGD oscillates; momentum and per-coordinate adaptive methods mitigate this ill-conditioning.

## 3. Adadelta

**Adagrad** accumulates squared gradients monotonically, causing its effective step size to vanish. **RMSProp** replaces the sum with an exponential moving average (EMA) of squared gradients, yet still requires tuning a global learning rate $$\eta$$ and produces parameter updates whose units do not match those of $$\mathbf{x}_t$$.

**Adadelta** (Zeiler, 2012) tracks **two** exponential moving averages with decay $$\rho \in (0, 1)$$ (typically $$\rho = 0.9$$ or $$0.95$$):

1. EMA of squared gradients:

$$
\mathbf{s}_t = \rho \mathbf{s}_{t-1} + (1 - \rho)\mathbf{g}_t \odot \mathbf{g}_t.
$$

2. Rescaled update using the EMA of squared previous updates $$\Delta \mathbf{x}_{t-1}$$:

$$
\mathbf{g}_t' = \frac{\sqrt{\Delta \mathbf{x}_{t-1} + \varepsilon}}{\sqrt{\mathbf{s}_t + \varepsilon}} \odot \mathbf{g}_t, \qquad \mathbf{x}_t = \mathbf{x}_{t-1} - \mathbf{g}_t'.
$$

3. EMA of squared parameter updates:

$$
\Delta \mathbf{x}_t = \rho \Delta \mathbf{x}_{t-1} + (1 - \rho)\mathbf{g}_t' \odot \mathbf{g}_t'.
$$

Because $$\sqrt{\Delta \mathbf{x}_{t-1} + \varepsilon} / \sqrt{\mathbf{s}_t + \varepsilon}$$ approximates the inverse diagonal curvature, Adadelta removes the manual global learning rate hyperparameter and maintains consistent units.

## 4. Adadelta Implementation

```python
import torch

def adadelta_step(params, s_states, delta_states, rho: float = 0.9, eps: float = 1e-5):
    with torch.no_grad():
        for p, s, delta in zip(params, s_states, delta_states):
            if p.grad is None:
                continue
            g = p.grad
            s.mul_(rho).addcmul_(g, g, value=1.0 - rho)
            step = torch.sqrt(delta + eps) / torch.sqrt(s + eps) * g
            p.sub_(step)
            delta.mul_(rho).addcmul_(step, step, value=1.0 - rho)

# Built-in PyTorch equivalent:
# optimizer = torch.optim.Adadelta(model.parameters(), rho=0.9, eps=1e-5)
```

## References

- Zeiler, M. D. (2012). *ADADELTA: An Adaptive Learning Rate Method*. arXiv:1212.5701.
- Boyd, S., & Vandenberghe, L. (2004). *Convex Optimization*. Cambridge University Press.
- Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. (2023). *Dive into Deep Learning*, Sections 12.2 and 12.9.
