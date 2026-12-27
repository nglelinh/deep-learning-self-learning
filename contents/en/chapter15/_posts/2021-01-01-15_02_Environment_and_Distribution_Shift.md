---
layout: post
title: 15-02 Environment and Distribution Shift
chapter: '15'
order: 5
owner: "Deep Learning Course"
lang: en
categories:
  - chapter15
---

The i.i.d. assumption posits that training data $$p(x, y)$$ and deployment data $$q(x, y)$$ follow the same joint distribution. In practice, distributions change across time, geography, sensors, or feedback loops induced by the model itself—a phenomenon known as **distribution shift**.

## 1. Taxonomy of Distribution Shifts

Factorizing the joint distribution as $$p(x, y) = p(y \mid x)p(x) = p(x \mid y)p(y)$$ yields three primary shift regimes:

| Shift Type | What Changes | What Remains Invariant | Example |
| :--- | :--- | :--- | :--- |
| **Covariate Shift** | $$q(x) \neq p(x)$$ | $$q(y \mid x) = p(y \mid x)$$ | Training on natural photographs, testing on sketches |
| **Label Shift** | $$q(y) \neq p(y)$$ | $$q(x \mid y) = p(x \mid y)$$ | Seasonal flu prevalence spikes while symptom distributions $$p(x \mid y)$$ stay fixed |
| **Concept Shift** | $$q(y \mid x) \neq p(y \mid x)$$ | Possibly $$q(x) = p(x)$$ | Spam definitions or user preferences evolve over time |

## 2. Covariate Shift Correction via Importance Weighting

When $$q(y \mid x) = p(y \mid x)$$ and $$\text{supp}(q) \subseteq \text{supp}(p)$$, expected risk under the target distribution $$q$$ equals a weighted expectation under the source distribution $$p$$:

$$
\mathbb{E}_{(x,y) \sim q}[\ell(f(x), y)] = \int \ell(f(x), y)\, q(x)\, p(y \mid x)\, dx\, dy = \mathbb{E}_{(x,y) \sim p}\!\left[\beta(x)\,\ell(f(x), y)\right],
$$

where the importance weight is the density ratio

$$
\beta(x) = \frac{q(x)}{p(x)}.
$$

### Estimating $$\beta(x)$$ with a Domain Classifier
Rather than estimating two high-dimensional densities separately, label unlabeled target examples as $$z = +1$$ and source examples as $$z = -1$$ (with balanced counts) and train a logistic classifier $$h(x)$$ predicting $$P(z = 1 \mid x) = \sigma(h(x))$$. By Bayes' rule:

$$
\beta(x) = \frac{q(x)}{p(x)} = \frac{P(z = 1 \mid x)}{P(z = -1 \mid x)} = \exp(h(x)).
$$

In practice, clip weights to $$\beta_i = \min(\exp(h(x_i)), c)$$ so outlier ratios do not destabilize gradient variance.

## 3. Label Shift Correction

When $$q(x \mid y) = p(x \mid y)$$ and class priors shift, define the class-ratio vector $$\mathbf{w}$$ with $$w_k = q(y = k) / p(y = k)$$. Let $$\mathbf{C} \in \mathbb{R}^{K \times K}$$ be the normalized confusion matrix of a source classifier $$\hat{f}$$ on held-out source validation data ($$C_{ij} = p(\hat{f}(x) = i, y = j)$$), and let $$\boldsymbol{\mu}_q$$ be the predicted class frequencies on unlabeled target data ($$\mu_{q,i} = q(\hat{f}(x) = i)$$). Then

$$
\mathbf{C}\mathbf{w} = \boldsymbol{\mu}_q \implies \hat{\mathbf{w}} = \mathbf{C}^{-1}\boldsymbol{\mu}_q
$$

(or solved via non-negative least squares). Retraining with class-weighted loss $$\hat{w}_{y_i}\ell(f(x_i), y_i)$$ corrects the shift.

## 4. Handling Concept Shift

When the conditional relationship $$p(y \mid x)$$ itself drifts, reweighting historical data cannot recover the new target function. Standard remedies include:

- **Continuous drift monitoring:** track validation metrics and output distributions over sliding windows.
- **Periodic retraining or online updates:** downweight stale records and incorporate freshly labeled samples.

## 5. Covariate Shift Correction Snippet

```python
import torch
import torch.nn as nn

def estimate_importance_weights(X_src: torch.Tensor, X_tgt: torch.Tensor, clip_max: float = 10.0) -> torch.Tensor:
    """Estimate beta(x) = q(x)/p(x) via a binary domain classifier."""
    n_src, n_tgt = len(X_src), len(X_tgt)
    X_dom = torch.cat([X_src, X_tgt], dim=0)
    z_dom = torch.cat([torch.zeros(n_src), torch.ones(n_tgt)], dim=0)

    clf = nn.Linear(X_src.shape[1], 1)
    opt = torch.optim.Adam(clf.parameters(), lr=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()

    for _ in range(200):
        opt.zero_grad()
        loss = loss_fn(clf(X_dom).squeeze(-1), z_dom)
        loss.backward()
        opt.step()

    with torch.no_grad():
        logits_src = clf(X_src).squeeze(-1)
        beta = torch.exp(logits_src) * (n_src / n_tgt)
        return torch.clamp(beta, max=clip_max)
```

## References

- Shimodaira, H. (2000). *Improving predictive inference under covariate shift by weighting the log-likelihood function*. Journal of Statistical Planning and Inference.
- Lipton, Z. C., Wang, Y.-X., & Smola, A. J. (2018). *Detecting and Correcting for Label Shift with Black Box Predictors*. ICML.
- Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. (2023). *Dive into Deep Learning*, Section 4.7.
