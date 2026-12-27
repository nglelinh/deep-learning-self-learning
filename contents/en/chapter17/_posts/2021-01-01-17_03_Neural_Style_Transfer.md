---
layout: post
title: 17-03 Neural Style Transfer
chapter: '17'
order: 6
owner: "Deep Learning Course"
lang: en
categories:
  - chapter17
---

**Neural Style Transfer** (Gatys et al., 2016) synthesizes an image $$\hat{\mathbf{X}}$$ that preserves the high-level layout of a content image $$\mathbf{X}_c$$ while adopting the textures, brushwork, and color statistics of a style image $$\mathbf{X}_s$$. Instead of updating network weights, a pretrained CNN (such as VGG-19) is frozen and gradient descent optimizes **the pixels of $$\hat{\mathbf{X}}$$ directly**.

## 1. Content Loss

Deep CNN layers encode global object structure. Letting $$\mathbf{F}^{(\ell)}(\mathbf{X}) \in \mathbb{R}^{C_\ell \times M_\ell}$$ denote the spatially flattened feature map ($$M_\ell = H_\ell W_\ell$$) at layer $$\ell$$, the content loss measures squared distance between feature activations:

$$
\mathcal{L}_{\text{content}}(\hat{\mathbf{X}}, \mathbf{X}_c) = \frac{1}{C_\ell M_\ell}\Vert \mathbf{F}^{(\ell)}(\hat{\mathbf{X}}) - \mathbf{F}^{(\ell)}(\mathbf{X}_c) \Vert_F^2.
$$

## 2. Gram Matrix and Style Loss

Visual style (texture, color co-occurrence, stroke patterns) is captured by **cross-channel feature correlations** across multiple shallow-to-deep layers rather than spatial coordinates. For $$\mathbf{F}^{(\ell)} \in \mathbb{R}^{C_\ell \times M_\ell}$$, the normalized **Gram matrix** is

$$
\mathbf{G}^{(\ell)}(\mathbf{X}) = \frac{1}{C_\ell M_\ell}\,\mathbf{F}^{(\ell)}(\mathbf{X})\,\mathbf{F}^{(\ell)}(\mathbf{X})^\top \in \mathbb{R}^{C_\ell \times C_\ell}.
$$

Entry $$G_{ij}^{(\ell)}$$ records the average inner product between channels $$i$$ and $$j$$, discarding spatial position while retaining texture statistics. Over style layers $$\mathcal{S}$$, the style loss is

$$
\mathcal{L}_{\text{style}}(\hat{\mathbf{X}}, \mathbf{X}_s) = \sum_{\ell \in \mathcal{S}} w_\ell \Vert \mathbf{G}^{(\ell)}(\hat{\mathbf{X}}) - \mathbf{G}^{(\ell)}(\mathbf{X}_s) \Vert_F^2.
$$

## 3. Total Variation Denoising

Direct pixel optimization often introduces high-frequency noise. Adding **Total Variation (TV) regularization** encourages local spatial smoothness:

$$
\mathcal{L}_{\text{tv}}(\hat{\mathbf{X}}) = \frac{1}{2}\sum_{i,j}\left(\vert \hat{X}_{i, j+1} - \hat{X}_{i,j} \vert + \vert \hat{X}_{i+1, j} - \hat{X}_{i,j} \vert\right).
$$

The composite objective with weights $$\alpha, \beta, \gamma$$ is

$$
\mathcal{L}(\hat{\mathbf{X}}) = \alpha\mathcal{L}_{\text{content}} + \beta\mathcal{L}_{\text{style}} + \gamma\mathcal{L}_{\text{tv}}.
$$

## 4. Gram Matrix and Loss Implementation in PyTorch

```python
import torch
import torch.nn.functional as F

def gram_matrix(feat: torch.Tensor) -> torch.Tensor:
    """feat shape (1, C, H, W) -> normalized Gram matrix (C, C)."""
    _, c, h, w = feat.shape
    f = feat.view(c, h * w)
    return (f @ f.t()) / (c * h * w)

def tv_loss(img: torch.Tensor) -> torch.Tensor:
    return 0.5 * (
        torch.abs(img[:, :, 1:, :] - img[:, :, :-1, :]).mean()
        + torch.abs(img[:, :, :, 1:] - img[:, :, :, :-1]).mean()
    )

def style_transfer_loss(gen_feats, content_feats, style_grams, alpha=1.0, beta=1e3, gamma=10.0, gen_img=None):
    c_loss = sum(F.mse_loss(g, c) for g, c in zip(gen_feats["content"], content_feats))
    s_loss = sum(F.mse_loss(gram_matrix(g), sg) for g, sg in zip(gen_feats["style"], style_grams))
    return alpha * c_loss + beta * s_loss + gamma * tv_loss(gen_img)
```

## References

- Gatys, L. A., Ecker, A. S., & Bethge, M. (2016). *Image Style Transfer Using Convolutional Neural Networks*. CVPR.
- Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. (2023). *Dive into Deep Learning*, Section 14.12.
