---
layout: post
title: 02-05 Linear Regression and Softmax Regression
chapter: '02'
order: 10
owner: "Deep Learning Course"
lang: en
categories:
  - chapter02
---

Linear regression and softmax regression are the two canonical single-layer neural networks for regression and multiclass classification. Most deep architectures can be viewed as a nonlinear feature extractor followed by a linear or softmax output layer.

## 1. Linear Regression

### 1.1 Model and Objective

Given an input vector $$\mathbf{x} \in \mathbb{R}^d$$, linear regression predicts a scalar $$\hat{y} \in \mathbb{R}$$ via an affine transformation:

$$
\hat{y} = \mathbf{w}^\top \mathbf{x} + b.
$$

On a dataset $$\{(\mathbf{x}_i, y_i)\}_{i=1}^n$$ stacked into $$\mathbf{X} \in \mathbb{R}^{n \times d}$$ and $$\mathbf{y} \in \mathbb{R}^n$$, the Mean Squared Error (MSE) objective is

$$
L(\mathbf{w}, b) = \frac{1}{2n}\sum_{i=1}^n (\mathbf{w}^\top \mathbf{x}_i + b - y_i)^2 = \frac{1}{2n}\Vert \mathbf{X}\mathbf{w} + b\mathbf{1} - \mathbf{y} \Vert_2^2.
$$

### 1.2 Closed-Form Solution and Mini-Batch SGD

Absorbing $$b$$ into $$\mathbf{w}$$ by appending a column of ones to $$\mathbf{X}$$, setting $$\nabla_{\mathbf{w}} L = \mathbf{0}$$ yields the normal equation:

$$
\mathbf{X}^\top \mathbf{X}\mathbf{w}^* = \mathbf{X}^\top \mathbf{y} \implies \mathbf{w}^* = (\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top \mathbf{y}
$$

whenever $$\mathbf{X}^\top \mathbf{X}$$ is invertible. Matrix inversion scales as $$O(d^3)$$, so large-scale problems use mini-batch stochastic gradient descent:

$$
\mathbf{w} \leftarrow \mathbf{w} - \frac{\eta}{\vert \mathcal{B}\vert}\sum_{i \in \mathcal{B}} (\mathbf{w}^\top \mathbf{x}_i + b - y_i)\mathbf{x}_i, \qquad b \leftarrow b - \frac{\eta}{\vert \mathcal{B}\vert}\sum_{i \in \mathcal{B}} (\mathbf{w}^\top \mathbf{x}_i + b - y_i).
$$

### 1.3 Probabilistic Interpretation

Assuming $$y = \mathbf{w}^\top \mathbf{x} + b + \varepsilon$$ with Gaussian noise $$\varepsilon \sim \mathcal{N}(0, \sigma^2)$$, minimizing MSE is exact maximum likelihood estimation (MLE) of $$(\mathbf{w}, b)$$.

## 2. Softmax Regression

### 2.1 Model and Probability Distribution

For $$q$$-class classification, a single linear layer maps $$\mathbf{x} \in \mathbb{R}^d$$ to logits $$\mathbf{o} = \mathbf{W}^\top \mathbf{x} + \mathbf{b} \in \mathbb{R}^q$$ ($$\mathbf{W} \in \mathbb{R}^{d \times q}$$), and the softmax operator converts logits into a valid probability distribution:

$$
\hat{y}_j = \text{softmax}(\mathbf{o})_j = \frac{\exp(o_j)}{\sum_{k=1}^q \exp(o_k)}, \qquad j = 1, \dots, q.
$$

### 2.2 Cross-Entropy Loss and Gradient

With a one-hot target $$\mathbf{y} \in \{0,1\}^q$$ ($$y_c = 1$$ for the true class $$c$$), the cross-entropy loss (negative log-likelihood of the categorical distribution) is

$$
\ell(\mathbf{y}, \hat{\mathbf{y}}) = -\sum_{j=1}^q y_j \ln \hat{y}_j = -\ln \hat{y}_c = -o_c + \ln \sum_{k=1}^q \exp(o_k).
$$

Its gradient with respect to each logit $$o_j$$ simplifies to

$$
\frac{\partial \ell(\mathbf{y}, \hat{\mathbf{y}})}{\partial o_j} = \hat{y}_j - y_j.
$$

### 2.3 Numerical Stability via Log-Sum-Exp

Large logits cause $$\exp(o_j)$$ to overflow. Because softmax is shift-invariant, subtracting $$m = \max_k o_k$$ gives the numerically stable form:

$$
\ln \hat{y}_j = (o_j - m) - \ln \sum_{k=1}^q \exp(o_k - m).
$$

In PyTorch, `nn.CrossEntropyLoss` combines `LogSoftmax` and `NLLLoss` using this formulation, so the network outputs raw logits $$\mathbf{o}$$.

## 3. Worked Example

For logits $$\mathbf{o} = [2.0, 1.0, 0.0]$$ and true class index $$0$$, set $$m = 2.0$$:

- $$o - m = [0.0, -1.0, -2.0]$$
- $$\sum_k e^{o_k - m} = 1 + e^{-1} + e^{-2} \approx 1.5032$$
- $$\hat{\mathbf{y}} \approx [0.6652, 0.2447, 0.0900]$$
- $$\ell = -\ln(0.6652) \approx 0.4076$$, and $$\nabla_{\mathbf{o}}\ell = \hat{\mathbf{y}} - \mathbf{y} \approx [-0.3348, 0.2447, 0.0900]$$.

## 4. Concise PyTorch Implementation

```python
import torch
import torch.nn as nn

# 1. Linear regression: d=4 -> 1
lin_model = nn.Linear(4, 1)
mse_loss = nn.MSELoss()

X = torch.randn(32, 4)
y_reg = X @ torch.tensor([[2.0], [-1.5], [0.5], [3.0]]) + 1.0
loss_reg = mse_loss(lin_model(X), y_reg)

# 2. Softmax regression: d=4 -> q=3 classes (raw logits)
clf_model = nn.Linear(4, 3)
ce_loss = nn.CrossEntropyLoss()

y_cls = torch.randint(0, 3, (32,))
loss_cls = ce_loss(clf_model(X), y_cls)
```

## 5. Generalization in Linear Models

Even linear models can overfit when $$d > n$$ or features are collinear. Adding $$L_2$$ regularization (weight decay, Chapter 09) changes the normal equation to Ridge regression $$(\mathbf{X}^\top \mathbf{X} + \lambda \mathbf{I})^{-1}\mathbf{X}^\top \mathbf{y}$$, guaranteeing invertibility and reducing estimator variance.

## References

- Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. (2023). *Dive into Deep Learning*, Chapters 3–4.
