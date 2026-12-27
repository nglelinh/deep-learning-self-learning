---
layout: post
title: 25-02 Gaussian Processes
chapter: '25'
order: 3
owner: "Deep Learning Course"
lang: en
categories:
  - chapter25
---

A **Gaussian Process (GP)** is a non-parametric probabilistic model that defines a prior directly over functions, providing closed-form predictive uncertainty and a direct theoretical link to infinite-width neural networks.

## 1. Definition and Gaussian Process Priors

A random function $$f: \mathcal{X} \to \mathbb{R}$$ follows a **Gaussian Process**, written $$f(\mathbf{x}) \sim \mathcal{GP}(m(\mathbf{x}), k(\mathbf{x}, \mathbf{x}'))$$, if for every finite collection of inputs $$\{\mathbf{x}_1, \dots, \mathbf{x}_n\} \subset \mathcal{X}$$, the vector $$\mathbf{f} = (f(\mathbf{x}_1), \dots, f(\mathbf{x}_n))^\top$$ is multivariate Gaussian:

$$
\mathbf{f} \sim \mathcal{N}(\mathbf{m}, \mathbf{K}), \qquad m_i = m(\mathbf{x}_i), \quad K_{ij} = k(\mathbf{x}_i, \mathbf{x}_j),
$$

where $$m(\mathbf{x})$$ is the **mean function** (often $$0$$ after centering) and $$k(\mathbf{x}, \mathbf{x}')$$ is a symmetric, positive semidefinite **covariance kernel**.

### Common Kernels

| Kernel | Formula $$k(\mathbf{x}, \mathbf{x}')$$ | Sample Path Properties |
| :--- | :--- | :--- |
| RBF (Squared Exponential) | $$\sigma_f^2 \exp\!\left(-\frac{\Vert \mathbf{x} - \mathbf{x}'\Vert_2^2}{2\ell^2}\right)$$ | Infinitely differentiable, very smooth |
| Matérn-$$3/2$$ | $$\sigma_f^2 \left(1 + \frac{\sqrt{3}\,r}{\ell}\right)\exp\!\left(-\frac{\sqrt{3}\,r}{\ell}\right)$$, $$r = \Vert \mathbf{x}-\mathbf{x}'\Vert_2$$ | Once differentiable, suited to physical processes |
| Periodic | $$\sigma_f^2 \exp\!\left(-\frac{2\sin^2(\pi \vert x - x'\vert / p)}{\ell^2}\right)$$ | Models repeating structure with period $$p$$ |

Here $$\ell$$ is the lengthscale and $$\sigma_f^2$$ is the signal variance.

## 2. Exact Posterior Inference for GP Regression

Under i.i.d. Gaussian observation noise $$y_i = f(\mathbf{x}_i) + \varepsilon_i$$ with $$\varepsilon_i \sim \mathcal{N}(0, \sigma_n^2)$$, the joint distribution of training targets $$\mathbf{y}$$ and test function values $$\mathbf{f}_*$$ at $$\mathbf{X}_*$$ is

$$
\begin{bmatrix} \mathbf{y} \\ \mathbf{f}_* \end{bmatrix} \sim \mathcal{N}\!\left(\mathbf{0}, \begin{bmatrix} \mathbf{K} + \sigma_n^2 \mathbf{I} & \mathbf{K}_* \\ \mathbf{K}_*^\top & \mathbf{K}_{**} \end{bmatrix}\right),
$$

with $$\mathbf{K} = k(\mathbf{X}, \mathbf{X})$$, $$\mathbf{K}_* = k(\mathbf{X}, \mathbf{X}_*)$$, and $$\mathbf{K}_{**} = k(\mathbf{X}_*, \mathbf{X}_*)$$. Conditioning on $$\mathbf{y}$$ yields the exact Gaussian posterior $$\mathbf{f}_* \mid \mathbf{X}, \mathbf{y}, \mathbf{X}_* \sim \mathcal{N}(\boldsymbol{\mu}_*, \boldsymbol{\Sigma}_*)$$:

$$
\boldsymbol{\mu}_* = \mathbf{K}_*^\top (\mathbf{K} + \sigma_n^2 \mathbf{I})^{-1}\mathbf{y}, \qquad \boldsymbol{\Sigma}_* = \mathbf{K}_{**} - \mathbf{K}_*^\top (\mathbf{K} + \sigma_n^2 \mathbf{I})^{-1}\mathbf{K}_*.
$$

Predictive variance contracts near training observations and reverts smoothly toward the prior variance $$\sigma_f^2$$ far from observed data.

## 3. Kernel Hyperparameter Learning via Log Marginal Likelihood

Kernel hyperparameters $$\boldsymbol{\theta} = (\ell, \sigma_f, \sigma_n)$$ are fitted by maximizing the **log marginal likelihood**:

$$
\ln p(\mathbf{y} \mid \mathbf{X}, \boldsymbol{\theta}) = -\frac{1}{2}\mathbf{y}^\top \mathbf{K}_y^{-1}\mathbf{y} - \frac{1}{2}\ln\vert \mathbf{K}_y\vert - \frac{n}{2}\ln(2\pi), \qquad \mathbf{K}_y = \mathbf{K} + \sigma_n^2 \mathbf{I}.
$$

The quadratic term measures data fit while $$-\frac{1}{2}\ln\vert \mathbf{K}_y\vert$$ penalizes model complexity automatically.

**Computational scaling:** Cholesky factorization of $$\mathbf{K}_y$$ requires $$O(n^3)$$ time and $$O(n^2)$$ memory, making exact GPs practical up to $$n \lesssim 10^4$$ (e.g., surrogate models for Bayesian hyperparameter optimization in Chapter 03); larger datasets rely on sparse inducing-point approximations.

## 4. Connection to Neural Networks (NNGP)

Neal (1996) and Lee et al. (2018) proved that a multi-layer neural network with i.i.d. zero-mean Gaussian weights scaled by $$1/\sqrt{d_{\text{in}}}$$ converges in distribution to a **Neural Network Gaussian Process (NNGP)** as hidden widths tend to infinity. Together with the Neural Tangent Kernel (NTK), GPs provide an analytical framework for studying generalization and uncertainty in deep networks.

## 5. Exact GP Regression in PyTorch

```python
import torch

def rbf_kernel(x1: torch.Tensor, x2: torch.Tensor, lengthscale: float = 1.0, variance: float = 1.0) -> torch.Tensor:
    dist_sq = torch.cdist(x1, x2).pow(2)
    return variance * torch.exp(-0.5 * dist_sq / (lengthscale ** 2))

def gp_predict(X_train, y_train, X_test, lengthscale=1.0, variance=1.0, noise_var=1e-2):
    K = rbf_kernel(X_train, X_train, lengthscale, variance)
    K_y = K + noise_var * torch.eye(len(X_train), dtype=X_train.dtype)
    K_s = rbf_kernel(X_train, X_test, lengthscale, variance)
    K_ss = rbf_kernel(X_test, X_test, lengthscale, variance)

    L = torch.linalg.cholesky(K_y)
    alpha = torch.cholesky_solve(y_train.unsqueeze(-1), L).squeeze(-1)
    mu = K_s.t() @ alpha
    v = torch.linalg.solve_triangular(L, K_s, upper=False)
    cov = K_ss - v.t() @ v
    return mu, cov.diag().clamp_min(1e-9)
```

## References

- Rasmussen, C. E., & Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning*. MIT Press.
- Lee, J. et al. (2018). *Deep Neural Networks as Gaussian Processes*. ICLR.
- Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. (2023). *Dive into Deep Learning*, Chapter 18.
