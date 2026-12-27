---
layout: post
title: 00-04-03 Likelihood and Maximum Likelihood Estimation (MLE)
chapter: '00'
order: 23
owner: "Deep Learning Course"
categories:
- chapter00
lang: en
---

Standard loss functions in deep learning—Mean Squared Error (MSE) for regression, Binary Cross-Entropy for binary classification, and Categorical Cross-Entropy for multiclass classification—all arise from a single statistical principle: **Maximum Likelihood Estimation (MLE)**.

## 1. Probability vs. Likelihood

Given a parametric model with density or mass function $$p(x \mid \theta)$$:

- **Probability** fixes the parameter $$\theta$$ and evaluates how likely different outcomes $$x$$ are: $$x \mapsto p(x \mid \theta)$$.
- **Likelihood** fixes the observed dataset $$\mathcal{D} = \{x_1, \dots, x_N\}$$ and evaluates how well each parameter value $$\theta$$ explains the data:

$$
\mathcal{L}(\theta \mid \mathcal{D}) = \prod_{i=1}^N p(x_i \mid \theta)
$$

under the i.i.d. (independent and identically distributed) assumption.

## 2. Log-Likelihood and Negative Log-Likelihood (NLL)

Products of many probabilities underflow in floating-point arithmetic. Because $$\ln(\cdot)$$ is strictly increasing, maximizing $$\mathcal{L}(\theta \mid \mathcal{D})$$ is equivalent to maximizing the **log-likelihood** or minimizing the **Negative Log-Likelihood (NLL)**:

$$
\hat{\theta}_{\text{MLE}} = \arg\max_{\theta} \sum_{i=1}^N \ln p(x_i \mid \theta) = \arg\min_{\theta} \left( -\sum_{i=1}^N \ln p(x_i \mid \theta) \right).
$$

## 3. Canonical Examples

### 3.1 Bernoulli Coin Toss

Suppose $$N$$ independent tosses yield $$k$$ heads ($$x_i \in \{0,1\}$$) with head probability $$\theta \in (0,1)$$. Then

$$
\ln \mathcal{L}(\theta) = k \ln \theta + (N - k) \ln (1 - \theta).
$$

Setting $$\frac{d}{d\theta}\ln \mathcal{L}(\theta) = \frac{k}{\theta} - \frac{N-k}{1-\theta} = 0$$ gives $$\hat{\theta}_{\text{MLE}} = \frac{k}{N}$$.

### 3.2 Univariate Gaussian Distribution

For $$x_1, \dots, x_N \sim \mathcal{N}(\mu, \sigma^2)$$,

$$
\ln \mathcal{L}(\mu, \sigma^2) = -\frac{N}{2}\ln(2\pi \sigma^2) - \frac{1}{2\sigma^2}\sum_{i=1}^N (x_i - \mu)^2.
$$

Taking partial derivatives with respect to $$\mu$$ and $$\sigma^2$$ yields

$$
\hat{\mu}_{\text{MLE}} = \frac{1}{N}\sum_{i=1}^N x_i, \qquad \hat{\sigma}^2_{\text{MLE}} = \frac{1}{N}\sum_{i=1}^N (x_i - \hat{\mu}_{\text{MLE}})^2.
$$

Note that $$\hat{\sigma}^2_{\text{MLE}}$$ is slightly biased (denominator $$N$$ instead of $$N-1$$), but it is asymptotically unbiased and consistent as $$N \to \infty$$.

## 4. Connection to Deep Learning Loss Functions

| Task | Conditional Model $$p(y \mid x; \theta)$$ | Negative Log-Likelihood (up to constants) |
| :--- | :--- | :--- |
| Regression | $$\mathcal{N}(y \mid f_\theta(x), \sigma^2)$$ | $$\frac{1}{N}\sum_{i=1}^N (y_i - f_\theta(x_i))^2$$ (MSE) |
| Binary classification | $$\text{Bernoulli}(y \mid \sigma(f_\theta(x)))$$ | $$-\frac{1}{N}\sum_{i=1}^N [y_i \ln \hat{y}_i + (1-y_i)\ln(1-\hat{y}_i)]$$ (BCE) |
| Multiclass classification | $$\text{Categorical}(y \mid \text{softmax}(f_\theta(x)))$$ | $$-\frac{1}{N}\sum_{i=1}^N \ln \hat{p}_{i, y_i}$$ (Cross-Entropy) |

Minimizing NLL is also equivalent to minimizing the KL divergence $$D_{\text{KL}}(p_{\text{data}} \Vert p_\theta)$$ between the empirical data distribution and the model distribution.

## 5. Properties of MLE and Connection to MAP

Under standard regularity conditions, $$\hat{\theta}_{\text{MLE}}$$ is:

1. **Consistent:** $$\hat{\theta}_{\text{MLE}} \xrightarrow{p} \theta^*$$ as $$N \to \infty$$.
2. **Asymptotically normal and efficient:** it achieves the Cramér–Rao lower bound on variance in the large-sample limit.
3. **Invariant under reparameterization:** if $$\hat{\theta}$$ is the MLE of $$\theta$$, then $$g(\hat{\theta})$$ is the MLE of $$g(\theta)$$.

When $$N$$ is small, pure MLE can overfit. Adding a prior $$p(\theta)$$ leads to **Maximum A Posteriori (MAP)** estimation:

$$
\hat{\theta}_{\text{MAP}} = \arg\min_{\theta} \left( -\sum_{i=1}^N \ln p(x_i \mid \theta) - \ln p(\theta) \right).
$$

A zero-mean isotropic Gaussian prior on weights yields $$L_2$$ regularization (weight decay), while a Laplace prior yields $$L_1$$ regularization.

## 6. Minimal Numerical Verification in Python

```python
import numpy as np

rng = np.random.default_rng(42)
x = rng.normal(loc=3.0, scale=2.0, size=500)

mu_mle = np.mean(x)
var_mle = np.mean((x - mu_mle) ** 2)
print(f"mu_MLE = {mu_mle:.4f}, sigma_MLE = {np.sqrt(var_mle):.4f}")
```
